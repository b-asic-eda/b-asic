#include "simulation.hpp"

#include "../algorithm.hpp"
#include "../debug.hpp"
#include "compile.hpp"
#include "run.hpp"

#define NOMINMAX
#include <fmt/format.h>
#include <limits>
#include <map>
#include <memory>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <unordered_map>
#include <utility>

namespace nb = nanobind;

namespace asic {

simulation::simulation(nanobind::handle sfg, nb::object input_providers, nb::object data_type)
	: m_input_functions(nb::cast<std::size_t>(sfg.attr("input_count")), [](iteration_type) -> number { return number{}; })
	, m_input_samples(m_input_functions.size(), 1)
	, m_output_samples(nb::cast<std::size_t>(sfg.attr("output_count")), 1)
	, m_input_lengths(m_input_functions.size()) {
	auto const multirate = nb::cast<bool>(sfg.attr("is_multirate"));
	auto normalization = multirate ? sfg.attr("to_single_rate")() : nb::none();
	m_code = compile_simulation(multirate ? nb::handle(normalization.attr("sfg")) : sfg, !data_type.is_none());
	if (!data_type.is_none() || m_code.has_integers) {
		std::vector<input_kind> input_kinds;
		if (multirate) {
			auto const counts = nb::cast<std::vector<std::size_t>>(normalization.attr("input_samples"));
			std::size_t phase = 0;
			for (auto count : counts) {
				input_kinds.push_back(m_code.input_kinds.at(phase));
				phase += count;
			}
		} else
			input_kinds = m_code.input_kinds;
		m_finite = std::make_unique<finite_backend>(std::move(data_type), std::move(input_kinds));
	}
	// Forwarding a graph interface leaves the previous instruction's value on the stack.
	std::vector<result_index_type> source(m_code.result_keys.size());
	for (std::size_t i = 0; i < source.size(); ++i)
		source[i] = static_cast<result_index_type>(i);
	result_index_type previous = 0;
	for (auto const& op : m_code.instructions) {
		if (op.type == instruction_type::forward_value && m_code.integer_results[op.result_index] == m_code.integer_results[previous])
			source.at(op.result_index) = source.at(previous);
		previous = op.result_index;
	}
	std::map<std::vector<result_index_type>, std::size_t> layouts;
	auto add_trace = [&](result_key key, std::vector<result_index_type> phases, bool literal = false) {
		for (auto& index : phases)
			index = source.at(index);
		auto [it, inserted] = layouts.try_emplace(phases, m_traces.size());
		if (inserted)
			m_traces.push_back({std::move(phases), {}, false});
		auto& trace = m_traces[it->second];
		trace.keys.push_back(std::move(key));
		trace.literal |= literal;
	};
	if (multirate) {
		m_input_samples = nb::cast<std::vector<std::size_t>>(normalization.attr("input_samples"));
		m_output_samples = nb::cast<std::vector<std::size_t>>(normalization.attr("output_samples"));
		auto indices = std::unordered_map<result_key, result_index_type>{};
		for (auto const& [i, key] : enumerate(m_code.result_keys)) {
			indices.emplace(key, static_cast<result_index_type>(i));
		}
		for (auto const& [key, index] : m_code.result_aliases) {
			indices[key] = index;
		}
		auto const is_literal = nb::object(normalization.attr("constant_keys").attr("__contains__"));
		for (auto const& item : nb::cast<nb::dict>(normalization.attr("result_phases"))) {
			auto phases = std::vector<result_index_type>{};
			for (auto const phase : item.second) {
				phases.push_back(indices.at(nb::cast<result_key>(phase)));
			}
			add_trace(nb::cast<result_key>(item.first), std::move(phases), nb::cast<bool>(is_literal(item.first)));
		}
	} else {
		for (auto const& [index, key] : enumerate(m_code.result_keys))
			add_trace(key, {static_cast<result_index_type>(index)});
		for (auto const& [key, index] : m_code.result_aliases)
			add_trace(key, {index});
	}
	if (m_finite)
		m_finite->initialize(m_code, m_traces);
	else
		m_results.resize(m_traces.size());
	m_delays.reserve(m_code.delays.size());
	for (auto const& delay : m_code.delays) {
		m_delays.push_back(delay.initial_value);
	}
	if (!input_providers.is_none()) {
		this->set_inputs(input_providers);
	}
}

void simulation::set_input(std::size_t index, nb::handle input_provider) {
	if (index >= m_input_functions.size()) {
		throw nb::index_error(fmt::format("Input index out of range (expected 0-{}, got {})", m_input_functions.size() - 1, index).c_str());
	}
	this->replace_inputs({{index, nb::borrow<nb::object>(input_provider)}});
}

static input_function_type prepare_double_input(input_provider_type provider, std::optional<std::size_t>& samples) {
	if (auto* callable = std::get_if<input_function_type>(&provider))
		return std::move(*callable);
	if (auto* numeric = std::get_if<number>(&provider))
		return [value = *numeric](iteration_type) { return value; };
	auto& values = std::get<std::vector<number>>(provider);
	samples = values.size();
	return [values = std::move(values)](iteration_type n) { return values.at(n); };
}

void simulation::replace_inputs(input_replacements const& replacements) {
	auto lengths = m_input_lengths;
	std::vector<input_function_type> prepared;
	for (auto const& [index, provider] : replacements) {
		std::optional<std::size_t> samples;
		if (m_finite)
			samples = m_finite->input_length(provider);
		else
			prepared.push_back(prepare_double_input(nb::cast<input_provider_type>(provider), samples));

		if (!samples) {
			lengths[index].reset();
			continue;
		}
		auto const count = m_input_samples[index];
		if (*samples % count != 0)
			throw nb::value_error(fmt::format("Input arrays must contain whole simulation periods ({} samples per iteration for input {}).",
											 count, index).c_str());
		auto const periods = *samples / count;
		if (periods > std::numeric_limits<iteration_type>::max())
			throw nb::value_error("Simulation input length overflow");
		lengths[index] = static_cast<iteration_type>(periods);
	}

	std::optional<iteration_type> duration;
	for (auto length : lengths) {
		if (!length)
			continue;
		if (duration && duration != length)
			throw nb::value_error("Inconsistent input length for simulation");
		duration = length;
	}

	if (m_finite)
		m_finite->set_inputs(replacements);
	else
		for (std::size_t i = 0; i < replacements.size(); ++i)
			m_input_functions[replacements[i].first] = std::move(prepared[i]);
	m_input_lengths = std::move(lengths);
}

void simulation::set_inputs(nb::handle input_providers) {
	auto const providers = nb::tuple(input_providers);
	if (providers.size() != m_input_functions.size()) {
		throw nb::value_error(fmt::format("Wrong number of inputs supplied to simulation (expected {}, got {})",
										  m_input_functions.size(), providers.size()).c_str());
	}
	input_replacements replacements;
	for (std::size_t index = 0; index < providers.size(); ++index) {
		auto provider = providers[index];
		if (!provider.is_none())
			replacements.emplace_back(index, nb::borrow<nb::object>(provider));
	}
	this->replace_inputs(replacements);
}

nb::list simulation::step(bool save_results) {
	return this->run_for(1, save_results);
}

nb::list simulation::run_until(iteration_type iteration, bool save_results) {
	if (m_iteration >= iteration)
		return nb::list{};
	auto const capacity = m_saved_periods + (iteration - m_iteration);
	if (m_finite) {
		while (m_iteration < iteration) {
			m_finite->step(m_code, m_iteration, m_input_samples, save_results, m_traces, m_saved_periods, capacity);
			if (save_results)
				++m_saved_periods;
			++m_iteration;
		}
		return m_finite->outputs(m_output_samples);
	}
	if (save_results) {
		for (auto const& [i, trace] : enumerate(m_traces)) {
			auto const size = trace_size(capacity, trace.phases.size());
			if (size > m_results[i].capacity())
				m_results[i].reserve(std::max(size, 2 * m_results[i].size()));
		}
	}
	auto inputs = std::vector<number>(m_code.input_count);
	auto result = std::vector<number>{};
	simulation_state state;
	while (m_iteration < iteration) {
		ASIC_DEBUG_MSG("Running simulation iteration.");
		auto input_offset = std::size_t{};
		for (auto const& [i, function] : enumerate(m_input_functions)) {
			auto const count = m_input_samples[i];
			if (m_iteration > (std::numeric_limits<iteration_type>::max() - (count - 1)) / count) {
				throw nb::value_error("Simulation sample index overflow");
			}
			for (auto const phase : range(count)) {
				inputs[input_offset++] = function(static_cast<iteration_type>(m_iteration * count + phase));
			}
		}
		run_simulation(m_code, inputs, m_delays, state);
		result.clear();
		auto output_offset = std::size_t{};
		for (auto const count : m_output_samples) {
			output_offset += count;
			result.push_back(state.stack[output_offset - 1]);
		}
		if (save_results) {
			for (auto const& [i, trace] : enumerate(m_traces))
				for (auto phase : trace.phases)
					m_results[i].push_back(state.results[phase]);
			++m_saved_periods;
		}
		++m_iteration;
	}
	return nb::cast<nb::list>(nb::cast(result));
}

nb::list simulation::run_for(iteration_type iterations, bool save_results) {
	if (iterations > std::numeric_limits<iteration_type>::max() - m_iteration) {
		throw nb::value_error("Simulation iteration type overflow!");
	}
	return this->run_until(m_iteration + iterations, save_results);
}

nb::list simulation::run(bool save_results) {
	for (auto length : m_input_lengths) {
		if (length)
			return this->run_until(*length, save_results);
	}
	throw nb::index_error("Tried to run unlimited simulation");
}

iteration_type simulation::iteration() const noexcept {
	return m_iteration;
}

nanobind::tuple simulation::input_samples_per_iteration() const {
	return nb::tuple(nb::cast(m_input_samples));
}

nanobind::tuple simulation::output_samples_per_iteration() const {
	return nb::tuple(nb::cast(m_output_samples));
}

nanobind::dict simulation::results() const {
	if (m_finite)
		return m_finite->results(m_traces, m_saved_periods);
	auto results = nb::dict{};
	if (m_saved_periods) {
		for (auto const& [i, trace] : enumerate(m_traces))
			for (auto const& key : trace.keys)
				results[nb::cast(key)] = numpy_snapshot(m_results[i], m_results[i].size());
	}
	return results;
}

void simulation::clear_results() noexcept {
	if (m_finite)
		m_finite->clear_results();
	for (auto& trace : m_results)
		std::vector<number>{}.swap(trace);
	m_saved_periods = 0;
}

void simulation::clear_state() {
	if (m_finite)
		m_finite->clear_state();
	for (auto const& [i, delay] : enumerate(m_code.delays)) {
		m_delays[i] = delay.initial_value;
	}
}

} // namespace asic
