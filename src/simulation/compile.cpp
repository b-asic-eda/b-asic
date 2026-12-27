#include "compile.hpp"

#include "../algorithm.hpp"
#include "../debug.hpp"
#include "../span.hpp"
#include "format_code.hpp"

#define NOMINMAX
#include <Python.h>
#include <fmt/format.h>
#include <limits>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <optional>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace nb = nanobind;

namespace asic {

[[nodiscard]] static result_key key_base(nb::handle op, std::string_view prefix) {
	auto const graph_id = nb::cast<std::string>(op.attr("graph_id"));
	return (prefix.empty()) ? result_key{graph_id} : fmt::format("{}.{}", prefix, graph_id);
}

[[nodiscard]] static result_key key_of_output(nb::handle op, std::size_t output_index, std::string_view prefix) {
	auto base = key_base(op, prefix);
	if (base.empty()) {
		return fmt::format("out{}", output_index);
	}
	if (nb::cast<std::size_t>(op.attr("output_count")) == 1) {
		return base;
	}
	return fmt::format("{}.{}", base, output_index);
}

class compiler final {
public:
	explicit compiler(bool finite)
		: m_finite(finite) {}

	simulation_code compile(nb::handle sfg) {
		ASIC_DEBUG_MSG("Compiling code...");
		this->initialize_code(nb::cast<std::size_t>(sfg.attr("input_count")), nb::cast<std::size_t>(sfg.attr("output_count")));
		auto const resolved = nb::cast<nb::dict>(sfg.attr("validate_signal_types")());
		for (auto [port, kind] : resolved) {
			auto const type = nb::cast<std::string>(kind);
			if (type == "integer")
				m_integer_ports.insert(port.ptr());
			else if (type == "boolean")
				m_boolean_ports.insert(port.ptr());
		}
		m_code.has_integers = !m_integer_ports.empty();
		m_finite |= m_code.has_integers;
		for (auto input : sfg.attr("input_operations")) {
			auto kind = nb::cast<std::string>(resolved[input.attr("outputs")[nb::int_{0}]]);
			m_code.input_kinds.push_back(kind == "integer"                 ? input_kind::integer :
											 kind == "boolean" && m_finite ? input_kind::boolean :
																			 input_kind::algorithm);
		}
		auto deferred_delays = delay_queue{};
		this->add_outputs(sfg, deferred_delays);
		this->add_probes(sfg, std::string_view{}, push_sfg(sfg_info_stack{}, sfg, 0), deferred_delays);
		this->add_deferred_delays(std::move(deferred_delays));
		this->resolve_invalid_result_indices();
		ASIC_DEBUG_MSG("Compiled code:\n{}\n", format_compiled_simulation_code(m_code));
		return std::move(m_code);
	}

private:
	bool is_integer(nb::handle port) const {
		return m_integer_ports.count(port.ptr()) != 0;
	}
	std::unordered_set<PyObject*> m_integer_ports;
	std::unordered_set<PyObject*> m_boolean_ports;
	struct sfg_info final {
		nb::handle sfg;
		std::size_t prefix_length;

		sfg_info(nb::handle sfg, std::size_t prefix_length)
			: sfg(sfg)
			, prefix_length(prefix_length) {}

		[[nodiscard]] std::size_t find_input_operation_index(nb::handle op) const {
			auto index = std::size_t{};
			for (auto const in : sfg.attr("input_operations")) {
				if (in.is(op)) {
					return index;
				}
				++index;
			}
			throw nb::value_error("Stray Input operation in simulation SFG");
		}
	};

	using sfg_info_stack = std::vector<sfg_info>;
	using delay_queue = std::vector<std::tuple<std::size_t, nb::handle, std::string, sfg_info_stack>>;
	using added_output_cache = std::unordered_set<PyObject const*>;
	using added_result_cache = std::unordered_map<PyObject const*, result_index_type>;
	using added_custom_operation_cache = std::unordered_map<PyObject const*, std::size_t>;

	static constexpr auto no_result_index = std::numeric_limits<result_index_type>::max();

	operation_type type_of(nb::handle op) {
		auto const found = m_operation_types.find(op.ptr());
		if (found != m_operation_types.end())
			return found->second;
		// All Boolean gates, including the unary inverter, use the same LUT kernel.
		auto const type = nb::hasattr(op, "_boolean_truth_table") ? operation_type::bool2 :
																	operation_type_from_name(nb::cast<std::string>(op.attr("type_name")()));
		m_operation_types.emplace(op.ptr(), type);
		return type;
	}

	void initialize_code(std::size_t input_count, std::size_t output_count) {
		m_code.required_stack_size = 0;
		m_code.input_count = input_count;
		m_code.output_count = output_count;
	}

	void add_outputs(nb::handle sfg, delay_queue& deferred_delays) {
		for (auto const i : range(m_code.output_count)) {
			this->add_operation_output(sfg, i, std::string_view{}, sfg_info_stack{}, deferred_delays);
		}
	}

	void add_probes(nb::handle sfg, std::string_view prefix, sfg_info_stack const& sfg_stack, delay_queue& deferred_delays) {
		for (auto const op : sfg.attr("operations")) {
			auto const type = this->type_of(op);
			if (type == operation_type::probe || type == operation_type::sink) {
				auto const source = nb::object{op.attr("inputs")[nb::int_{0}].attr("connected_source")};
				if (source.is_none()) {
					throw nb::value_error("Missing source in observation.");
				}
				auto const pointer = source.ptr();
				if (m_added_results.count(pointer) == 0) {
					// Extra stack values follow the graph outputs and are discarded
					// by run_simulation. Compile otherwise unreachable branches too.
					this->add_source(op, 0, prefix, sfg_stack, deferred_delays);
				}
				if (type == operation_type::probe) {
					auto source_index = m_added_results.at(pointer);
					if (is_integer(op.attr("inputs")[nb::int_{0}]) && !m_code.integer_results[source_index]) {
						auto index = static_cast<result_index_type>(m_code.result_keys.size());
						m_code.result_keys.push_back(key_base(op, prefix));
						m_code.integer_results.push_back(true);
						this->add_instruction(instruction_type::push_result, source_index, 1).index = source_index;
						this->add_instruction(instruction_type::forward_value, index, 0);
					} else
						m_code.result_aliases.emplace_back(key_base(op, prefix), source_index);
				}
			} else if (type == operation_type::sfg) {
				this->add_probes(op, key_base(op, prefix), push_sfg(sfg_stack, op, prefix.size()), deferred_delays);
			}
		}
	}

	void add_deferred_delays(delay_queue&& deferred_delays) {
		while (!deferred_delays.empty()) {
			auto new_deferred_delays = delay_queue{};
			for (auto const& [delay_index, op, prefix, sfg_stack] : deferred_delays) {
				this->add_source(op, 0, prefix, sfg_stack, new_deferred_delays);
				this->add_instruction(instruction_type::update_delay, no_result_index, -1).index = delay_index;
			}
			deferred_delays = new_deferred_delays;
		}
	}

	void resolve_invalid_result_indices() {
		for (auto& instruction : m_code.instructions) {
			if (instruction.result_index == no_result_index) {
				instruction.result_index = static_cast<result_index_type>(m_code.result_keys.size());
			}
		}
	}

	[[nodiscard]] static sfg_info_stack push_sfg(sfg_info_stack const& sfg_stack, nb::handle sfg, std::size_t prefix_length) {
		auto const new_size = static_cast<std::size_t>(sfg_stack.size() + 1);
		auto new_sfg_stack = sfg_info_stack{};
		new_sfg_stack.reserve(new_size);
		for (auto const& info : sfg_stack) {
			new_sfg_stack.push_back(info);
		}
		new_sfg_stack.emplace_back(sfg, prefix_length);
		return new_sfg_stack;
	}

	[[nodiscard]] static sfg_info_stack pop_sfg(sfg_info_stack const& sfg_stack) {
		ASIC_ASSERT(!sfg_stack.empty());
		auto const new_size = static_cast<std::size_t>(sfg_stack.size() - 1);
		auto new_sfg_stack = sfg_info_stack{};
		new_sfg_stack.reserve(new_size);
		for (auto const& info : span{sfg_stack}.first(new_size)) {
			new_sfg_stack.push_back(info);
		}
		return new_sfg_stack;
	}

	instruction& add_instruction(instruction_type type, result_index_type result_index, std::ptrdiff_t stack_diff) {
		m_stack_depth += stack_diff;
		if (m_stack_depth < 0) {
			throw nb::value_error("Detected input/output count mismatch in simulation SFG");
		}
		if (auto const stack_size = static_cast<std::size_t>(m_stack_depth); stack_size > m_code.required_stack_size) {
			m_code.required_stack_size = stack_size;
		}
		auto& instruction = m_code.instructions.emplace_back();
		instruction.type = type;
		instruction.result_index = result_index;
		return instruction;
	}

	[[nodiscard]] std::optional<result_index_type> begin_operation_output(nb::handle op, std::size_t output_index,
																		  std::string_view prefix) {
		auto* const pointer = op.attr("outputs")[nb::int_{output_index}].ptr();
		if (m_incomplete_outputs.count(pointer) != 0) {
			// Make sure the output doesn't depend on its own value, unless it's a delay operation.
			if (this->type_of(op) != operation_type::t) {
				throw nb::value_error("Direct feedback loop detected in simulation SFG");
			}
		}
		// Try to add a new result.
		auto const [it, inserted] = m_added_results.try_emplace(pointer, static_cast<result_index_type>(m_code.result_keys.size()));
		if (inserted) {
			if (m_code.result_keys.size() >= static_cast<std::size_t>(std::numeric_limits<result_index_type>::max())) {
				throw nb::value_error(fmt::format("Simulation SFG requires too many outputs to be stored (limit: {})",
												  std::numeric_limits<result_index_type>::max())
										  .c_str());
			}
			m_code.result_keys.push_back(key_of_output(op, output_index, prefix));
			m_code.integer_results.push_back(m_integer_ports.count(pointer) != 0);
			m_incomplete_outputs.insert(pointer);
			return it->second;
		}
		// If the result has already been added, we reuse the old result and
		// return std::nullopt to indicate that we don't need to add all the required instructions again.
		this->add_instruction(instruction_type::push_result, it->second, 1).index = static_cast<std::size_t>(it->second);
		return std::nullopt;
	}

	void end_operation_output(nb::handle op, std::size_t output_index) {
		auto* const pointer = op.attr("outputs")[nb::int_{output_index}].ptr();
		[[maybe_unused]] auto const erased = m_incomplete_outputs.erase(pointer);
		ASIC_ASSERT(erased == 1);
	}

	[[nodiscard]] std::size_t try_add_custom_operation(nb::handle op) {
		auto const [it, inserted] = m_added_custom_operations.try_emplace(op.ptr(), m_added_custom_operations.size());
		if (inserted) {
			auto& custom_operation = m_code.custom_operations.emplace_back();
			custom_operation.evaluate_output = op.attr("evaluate_output");
			custom_operation.input_count = nb::cast<std::size_t>(op.attr("input_count"));
			custom_operation.output_count = nb::cast<std::size_t>(op.attr("output_count"));
		}
		return it->second;
	}

	[[nodiscard]] std::size_t add_delay_info(number initial_value, result_index_type result_index) {
		auto const delay_index = m_code.delays.size();
		auto& delay = m_code.delays.emplace_back();
		delay.initial_value = initial_value;
		delay.result_index = result_index;
		return delay_index;
	}

	void add_source(nb::handle op, std::size_t input_index, std::string_view prefix, sfg_info_stack const& sfg_stack,
					delay_queue& deferred_delays) {
		auto const signal = nb::object{op.attr("inputs")[nb::int_{input_index}].attr("signals")[nb::int_{0}]};
		auto const src = nb::handle{signal.attr("source")};
		auto const operation = nb::handle{src.attr("operation")};
		auto const index = nb::cast<std::size_t>(src.attr("index"));
		this->add_operation_output(operation, index, prefix, sfg_stack, deferred_delays);
	}

	void add_unary_operation_output(nb::handle op, result_index_type result_index, std::string_view prefix, sfg_info_stack const& sfg_stack,
									delay_queue& deferred_delays, instruction_type type) {
		this->add_source(op, 0, prefix, sfg_stack, deferred_delays);
		this->add_instruction(type, result_index, 0);
	}

	void add_binary_operation_output(nb::handle op, result_index_type result_index, std::string_view prefix,
									 sfg_info_stack const& sfg_stack, delay_queue& deferred_delays, instruction_type type) {
		this->add_source(op, 0, prefix, sfg_stack, deferred_delays);
		this->add_source(op, 1, prefix, sfg_stack, deferred_delays);
		this->add_instruction(type, result_index, -1);
	}

	void add_operation_inputs(nb::handle op, std::size_t output_index, std::size_t input_count, std::string_view prefix,
							  sfg_info_stack const& sfg_stack, delay_queue& deferred_delays) {
		auto required = std::vector<bool>(input_count, false);
		for (auto const index : op.attr("inputs_required_for_output")(output_index)) {
			required.at(nb::cast<std::size_t>(index)) = true;
		}
		for (auto const i : range(input_count)) {
			if (required[i]) {
				this->add_source(op, i, prefix, sfg_stack, deferred_delays);
			} else {
				// Evaluators still receive the full input list, but unused inputs
				// must not introduce dependencies (e.g. reflection-free adaptors).
				this->add_instruction(instruction_type::push_constant, no_result_index, 1).value = number{};
			}
		}
	}

	void add_operation_output(nb::handle op, std::size_t output_index, std::string_view prefix, sfg_info_stack const& sfg_stack,
							  delay_queue& deferred_delays) {
		auto const type = this->type_of(op);
		auto const real_valued = nb::hasattr(op, "real_valued") && nb::cast<std::optional<bool>>(op.attr("real_valued")).value_or(false);
		// Plain add/sub use direct bytecode; scaled or complex rotations use a compiled evaluator.
		auto const direct_addsub = (type == operation_type::add || type == operation_type::sub) && !nb::cast<bool>(op.attr("mul_j")) &&
			nb::cast<int>(op.attr("in0_scale")) == 0 && nb::cast<int>(op.attr("in1_scale")) == 0 &&
			nb::cast<int>(op.attr("out0_scale")) == 0;
		if (type == operation_type::out || type == operation_type::write) {
			this->add_source(op, 0, prefix, sfg_stack, deferred_delays);
		} else if (auto const result_index = this->begin_operation_output(op, output_index, prefix)) {
			if (m_finite && type != operation_type::in && type != operation_type::read && type != operation_type::t &&
				type != operation_type::sfg) {
				auto const input_count = nb::cast<std::size_t>(op.attr("input_count"));
				auto const index = m_code.finite_operations.size();
				bool integer_operands = false;
				for (auto port : op.attr("inputs"))
					integer_operands |= is_integer(port);
				auto const boolean_output = m_boolean_ports.count(op.attr("outputs")[nb::int_{output_index}].ptr()) != 0;
				m_code.finite_operations.push_back({nb::borrow<nb::object>(op),
													input_count,
													output_index,
													type,
													m_code.integer_results[*result_index],
													integer_operands,
													boolean_output});
				this->add_operation_inputs(op, output_index, input_count, prefix, sfg_stack, deferred_delays);
				this->add_instruction(instruction_type::finite, *result_index, std::ptrdiff_t{1} - static_cast<std::ptrdiff_t>(input_count))
					.index = index;
			} else if (type == operation_type::c) {
				this->add_instruction(instruction_type::push_constant, *result_index, 1).value = nb::cast<number>(op.attr("value"));
			} else if (type == operation_type::add && direct_addsub) {
				this->add_binary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::add);
			} else if (type == operation_type::sub && direct_addsub) {
				this->add_binary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::sub);
			} else if (type == operation_type::mul) {
				this->add_binary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::mul);
			} else if (type == operation_type::div && !real_valued) {
				this->add_binary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::div);
			} else if (type == operation_type::min) {
				this->add_binary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::min);
			} else if (type == operation_type::max) {
				this->add_binary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::max);
			} else if (type == operation_type::sqrt && !real_valued) {
				this->add_unary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::sqrt);
			} else if (type == operation_type::conj) {
				this->add_unary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::conj);
			} else if (type == operation_type::abs && !real_valued) {
				this->add_unary_operation_output(op, *result_index, prefix, sfg_stack, deferred_delays, instruction_type::abs);
			} else if (type == operation_type::cmul || type == operation_type::rot) {
				this->add_source(op, 0, prefix, sfg_stack, deferred_delays);
				this->add_instruction(instruction_type::cmul, *result_index, 0).value = nb::cast<number>(op.attr("value"));
			} else if (type == operation_type::r2bfly) {
				if (output_index == 0) {
					this->add_source(op, 0, prefix, sfg_stack, deferred_delays);
					this->add_source(op, 1, prefix, sfg_stack, deferred_delays);
					this->add_instruction(instruction_type::add, *result_index, -1);
				} else {
					this->add_source(op, 0, prefix, sfg_stack, deferred_delays);
					this->add_source(op, 1, prefix, sfg_stack, deferred_delays);
					this->add_instruction(instruction_type::sub, *result_index, -1);
				}
			} else if (type == operation_type::in || type == operation_type::read) {
				if (sfg_stack.empty()) {
					throw nb::value_error("Encountered Input operation outside SFG in simulation");
				}
				auto const& info = sfg_stack.back();
				auto const input_index = info.find_input_operation_index(op);
				if (sfg_stack.size() == 1) {
					this->add_instruction(instruction_type::push_input, *result_index, 1).index = input_index;
				} else {
					this->add_source(info.sfg, input_index, prefix.substr(0, info.prefix_length), pop_sfg(sfg_stack), deferred_delays);
					this->add_instruction(instruction_type::forward_value, *result_index, 0);
				}
			} else if (type == operation_type::t) {
				auto const delay_index = this->add_delay_info(m_finite ? number{} : nb::cast<number>(op.attr("initial_value")),
															  *result_index);
				if (m_finite) {
					m_code.delays[delay_index].exact_initial_value = op.attr("initial_value");
				}
				deferred_delays.emplace_back(delay_index, op, std::string{prefix}, sfg_stack);
				this->add_instruction(instruction_type::push_delay, *result_index, 1).index = delay_index;
			} else if (type == operation_type::sfg) {
				auto const output_op = nb::handle{op.attr("output_operations")[nb::int_{output_index}]};
				this->add_source(output_op, 0, key_base(op, prefix), push_sfg(sfg_stack, op, prefix.size()), deferred_delays);
				m_code.result_aliases.emplace_back(key_base(output_op, key_base(op, prefix)), *result_index);
				this->add_instruction(instruction_type::forward_value, *result_index, 0);
			} else if (auto native = compile_native_operation(op, output_index, type)) {
				auto const input_count = native->input_count;
				auto const native_index = m_code.native_operations.size();
				m_code.native_operations.push_back(std::move(*native));
				this->add_operation_inputs(op, output_index, input_count, prefix, sfg_stack, deferred_delays);
				this->add_instruction(instruction_type::native, *result_index, std::ptrdiff_t{1} - static_cast<std::ptrdiff_t>(input_count))
					.index = native_index;
			} else {
				auto const custom_operation_index = this->try_add_custom_operation(op);
				// Compiling sources can append custom operations and reallocate the vector.
				auto const input_count = m_code.custom_operations[custom_operation_index].input_count;
				this->add_operation_inputs(op, output_index, input_count, prefix, sfg_stack, deferred_delays);
				auto const custom_source_index = m_code.custom_sources.size();
				auto& custom_source = m_code.custom_sources.emplace_back();
				custom_source.custom_operation_index = custom_operation_index;
				custom_source.output_index = output_index;
				auto const stack_diff = std::ptrdiff_t{1} - static_cast<std::ptrdiff_t>(input_count);
				this->add_instruction(instruction_type::custom, *result_index, stack_diff).index = custom_source_index;
			}
			this->end_operation_output(op, output_index);
		}
	}

	simulation_code m_code{};
	std::unordered_map<PyObject const*, operation_type> m_operation_types{};
	bool m_finite;
	added_output_cache m_incomplete_outputs{};
	added_result_cache m_added_results{};
	added_custom_operation_cache m_added_custom_operations{};
	std::ptrdiff_t m_stack_depth = 0;
};

simulation_code compile_simulation(nanobind::handle sfg, bool finite) {
	return compiler{finite}.compile(sfg);
}

} // namespace asic
