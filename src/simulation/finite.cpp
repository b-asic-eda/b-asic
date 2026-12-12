#include "finite.hpp"

#include "../span.hpp"

#include <algorithm>
#include <apycfixed.h>
#include <apycfloat.h>
#include <apyfixed.h>
#include <apyfloat.h>
#include <cmath>
#include <functional>
#include <limits>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/string.h>
#include <variant>

namespace nb = nanobind;

namespace asic {
namespace {

using value = std::variant<bool, APyFixed, APyCFixed, APyFloat, APyCFloat>;
using evaluator = std::function<value(span<value const>)>;

bool complex_value(value const& x) {
	return std::holds_alternative<APyCFixed>(x) || std::holds_alternative<APyCFloat>(x);
}

bool truth(value const& x) {
	return std::visit(
		[](auto const& v) {
			if constexpr (std::is_same_v<std::decay_t<decltype(v)>, bool>) {
				return v;
			} else {
				return !v.is_zero();
			}
		},
		x);
}

APyCFixed join_fixed(APyFixed const& real, APyFixed const& imag) {
	auto const ib = std::max(real.int_bits(), imag.int_bits());
	auto const fb = std::max(real.frac_bits(), imag.frac_bits());
	auto const re = real.cast(ib, fb);
	auto const im = imag.cast(ib, fb);
	auto const limbs = re.read_data().size();
	auto data = std::vector<apy_limb_t>(2 * limbs);
	re.copy_n_to(data.begin(), limbs);
	im.copy_n_to(data.begin() + static_cast<std::ptrdiff_t>(limbs), limbs);
	auto result = APyCFixed(ib + fb, ib);
	result.copy_n_from(data.begin(), data.size());
	return result;
}

APyCFloat join_float(APyFloat const& real, APyFloat const& imag) {
	auto const spec = real.spec();
	return APyCFloat(real.get_data(), imag.get_data(), spec.exp_bits, spec.man_bits, spec.bias);
}

APyFixed fixed_real(value const& x) {
	if (auto const* v = std::get_if<APyFixed>(&x))
		return *v;
	if (auto const* v = std::get_if<APyCFixed>(&x))
		return v->get_real();
	return APyFixed(2, 2, {apy_limb_t(std::get<bool>(x))});
}

APyCFixed fixed_complex(value const& x) {
	if (auto const* v = std::get_if<APyCFixed>(&x))
		return *v;
	auto const real = fixed_real(x);
	return join_fixed(real, APyFixed(real.bits(), real.int_bits()));
}

APyFloat read_float(nb::handle x) {
	return APyFloat(nb::cast<bool>(x.attr("sign")),
					nb::cast<exp_t>(x.attr("exp")),
					nb::cast<man_t>(x.attr("man")),
					nb::cast<int>(x.attr("exp_bits")),
					nb::cast<int>(x.attr("man_bits")),
					nb::cast<exp_t>(x.attr("bias")));
}

struct floating_context final {
	QuantizationMode previous = get_float_quantization_mode();
	explicit floating_context(nb::handle apy, bool fixed) {
		if (!fixed)
			set_float_quantization_mode(
				static_cast<QuantizationMode>(nb::cast<int>(apy.attr("get_float_quantization_mode")().attr("value"))));
	}
	~floating_context() {
		set_float_quantization_mode(previous);
	}
};

// The installed Python wheel may use another compiler or nanobind ABI. Exchange
// documented bit patterns, never pointers or casts to its C++ scalar instances.
struct arithmetic final {
	nb::module_ apy = nb::module_::import_("apytypes");
	nb::object data_type;
	nb::object number_type = nb::module_::import_("numbers").attr("Number");
	bool fixed;
	bool force_complex;
	int first, second;
	QuantizationMode quantization;
	OverflowMode overflow;

	explicit arithmetic(nb::object type)
		: data_type(std::move(type)) {
		auto const version = nb::cast<std::string>(apy.attr("__version__"));
		if (version != apytypes_cpp_version) {
			auto const message = std::string("FastSimulation(data_type=...) currently supports Python APyTypes ") + apytypes_cpp_version +
				"; installed version is " + version;
			throw nb::value_error(message.c_str());
		}
		fixed = nb::cast<std::string>(data_type.attr("num_repr").attr("name")) == "FIXED_POINT";
		force_complex = nb::cast<bool>(data_type.attr("is_complex"));
		if (!nb::cast<bool>(data_type.attr("is_signed")) && fixed) {
			throw nb::value_error("APyTypes fixed-point arithmetic is signed");
		}
		auto const wl = nb::borrow<nb::object>(data_type.attr("wl"));
		first = nb::cast<int>(wl[0]);
		second = nb::cast<int>(wl[1]);
		quantization = static_cast<QuantizationMode>(
			nb::cast<int>(data_type.attr("quantization_mode").attr("to_apytypes")().attr("value")));
		overflow = static_cast<OverflowMode>(nb::cast<int>(data_type.attr("overflow_mode").attr("to_apytypes")().attr("value")));
		// Validate formats using the installed package's public constructors.
		if (fixed)
			apy.attr("APyFixed")(0, nb::arg("int_bits") = first, nb::arg("frac_bits") = second);
		else
			apy.attr("APyFloat")(0, 0, 0, nb::arg("exp_bits") = first, nb::arg("man_bits") = second);
	}

	value zero() const {
		if (fixed) {
			if (force_complex)
				return APyCFixed(first + second, first);
			return APyFixed(first + second, first);
		}
		if (force_complex)
			return APyCFloat(first, second, (exp_t{1} << (first - 1)) - 1);
		return APyFloat(first, second, std::nullopt);
	}

	APyFloat float_real(value const& x) const {
		if (auto const* v = std::get_if<APyFloat>(&x))
			return *v;
		if (auto const* v = std::get_if<APyCFloat>(&x))
			return v->get_real();
		return APyFloat::from_double(double(std::get<bool>(x)), first, second);
	}

	APyCFloat float_complex(value const& x) const {
		if (auto const* v = std::get_if<APyCFloat>(&x))
			return *v;
		auto const real = float_real(x);
		auto const spec = real.spec();
		return APyCFloat(real.get_data(), spec.exp_bits, spec.man_bits, spec.bias);
	}

	value real(value const& x) const {
		return fixed ? value{fixed_real(x)} : value{float_real(x)};
	}
	value imag(value const& x) const {
		if (auto const* v = std::get_if<APyCFixed>(&x))
			return v->get_imag();
		if (auto const* v = std::get_if<APyCFloat>(&x))
			return v->get_imag();
		if (auto const* v = std::get_if<APyFloat>(&x))
			return v->get_zero();
		return real(zero());
	}
	value join(value const& a, value const& b) const {
		return fixed ? value{join_fixed(fixed_real(a), fixed_real(b))} : value{join_float(float_real(a), float_real(b))};
	}
	value negate(value const& x) const {
		return std::visit(
			[&](auto const& v) -> value {
				if constexpr (std::is_same_v<std::decay_t<decltype(v)>, bool>)
					return negate(from_python(nb::int_(v)));
				else
					return -v;
			},
			x);
	}
	value rotate(value const& x) const {
		return join(negate(imag(x)), real(x));
	}

	value cast_output(value const& x) const {
		if (auto const* v = std::get_if<APyFixed>(&x))
			return v->cast(first, second, quantization, overflow);
		if (auto const* v = std::get_if<APyCFixed>(&x))
			return v->cast(first, second, quantization, overflow);
		return x; // APyFloat/APyCFloat operators round in their own formats.
	}

	template <class T>
	static value calculate(T const& a, T const& b, char op) {
		switch (op) {
			case '+':
				return a + b;
			case '-':
				return a - b;
			case '*':
				return a * b;
			case '/':
				return a / b;
		}
		throw nb::value_error("Unknown APyTypes arithmetic operation");
	}
	value binary(value const& a, value const& b, char op) const {
		if (fixed) {
			if (complex_value(a) || complex_value(b))
				return calculate(fixed_complex(a), fixed_complex(b), op);
			return calculate(fixed_real(a), fixed_real(b), op);
		}
		if (complex_value(a) || complex_value(b))
			return calculate(float_complex(a), float_complex(b), op);
		return calculate(float_real(a), float_real(b), op);
	}

	value shift(value const& x, int amount) const {
		if (auto const* v = std::get_if<APyFixed>(&x))
			return *v >> amount;
		if (auto const* v = std::get_if<APyCFixed>(&x))
			return *v >> amount;
		return binary(x, APyFloat::from_double(std::ldexp(1.0, -amount), first, second), '*');
	}
	bool less_equal(value const& a, value const& b) const {
		if (truth(imag(a)) || truth(imag(b)))
			throw nb::value_error("Ordered comparisons require real values");
		return fixed ? fixed_real(a) <= fixed_real(b) : float_real(a) <= float_real(b);
	}
	bool equal(value const& a, value const& b) const {
		if (fixed)
			return fixed_complex(a) == fixed_complex(b);
		return float_complex(a) == float_complex(b);
	}
	value absolute(value const& x) const {
		if (fixed)
			return fixed_real(x).abs();
		return float_real(x).abs();
	}

	bool scalar(nb::handle x) const {
		return nb::isinstance(x, number_type) || nb::isinstance(x, apy.attr("APyFixed")) || nb::isinstance(x, apy.attr("APyCFixed")) ||
			nb::isinstance(x, apy.attr("APyFloat")) || nb::isinstance(x, apy.attr("APyCFloat"));
	}

	value from_python(nb::handle x, bool quantize = true) const {
		auto finish = [&](value v) -> value {
			if (force_complex && !complex_value(v))
				v = join(v, real(zero()));
			return fixed && quantize ? cast_output(v) : v;
		};
		if (nb::isinstance<nb::bool_>(x))
			return nb::cast<bool>(x);
		if (nb::isinstance(x, apy.attr("APyFixed")) || nb::isinstance(x, apy.attr("APyCFixed"))) {
			auto read = [](nb::handle part) {
				return APyFixed(nb::cast<nb::int_>(part.attr("to_bits")()),
								nb::cast<int>(part.attr("int_bits")),
								nb::cast<int>(part.attr("frac_bits")));
			};
			if (nb::isinstance(x, apy.attr("APyCFixed"))) {
				auto const re = read(x.attr("real")), im = read(x.attr("imag"));
				return finish(fixed ? value{join_fixed(re, im)} :
									  value{join_float(APyFloat::from_fixed(re, first, second), APyFloat::from_fixed(im, first, second))});
			}
			auto const re = read(x);
			return finish(fixed ? value{re} : value{APyFloat::from_fixed(re, first, second)});
		}
		if (nb::isinstance(x, apy.attr("APyFloat")) || nb::isinstance(x, apy.attr("APyCFloat"))) {
			auto convert = [&](nb::handle part) -> value {
				auto const v = read_float(part);
				return fixed ? value{v.to_fixed()} : value{v.cast(first, second)};
			};
			if (nb::isinstance(x, apy.attr("APyCFloat")))
				return finish(join(convert(x.attr("real")), convert(x.attr("imag"))));
			return finish(convert(x));
		}
		if (PyIndex_Check(x.ptr())) {
			auto integer = nb::steal<nb::int_>(PyNumber_Index(x.ptr()));
			return finish(fixed ? value{APyFixed::from_unspecified_integer(integer)} :
								  value{APyFloat::from_integer(integer, first, second)});
		}
		auto const numeric = nb::cast<number>(x);
		auto convert = [&](double part) -> value {
			return fixed ? value{APyFixed::from_unspecified_double(part)} : value{APyFloat::from_double(part, first, second)};
		};
		if (numeric.imag() != 0 || force_complex)
			return finish(join(convert(numeric.real()), convert(numeric.imag())));
		return finish(convert(numeric.real()));
	}

	nb::object to_python(value const& x) const {
		return std::visit(
			[&](auto const& v) -> nb::object {
				using T = std::decay_t<decltype(v)>;
				if constexpr (std::is_same_v<T, bool>)
					return nb::bool_(v);
				else if constexpr (std::is_same_v<T, APyFixed> || std::is_same_v<T, APyCFixed>) {
					return apy.attr(std::is_same_v<T, APyFixed> ? "APyFixed" : "APyCFixed")(
						v.to_bits(), nb::arg("int_bits") = v.int_bits(), nb::arg("frac_bits") = v.frac_bits());
				} else if constexpr (std::is_same_v<T, APyFloat>) {
					auto const d = v.get_data();
					auto const s = v.spec();
					return apy.attr("APyFloat")(
						d.sign, d.exp, d.man, nb::arg("exp_bits") = s.exp_bits, nb::arg("man_bits") = s.man_bits, nb::arg("bias") = s.bias);
				} else {
					auto const re = v.get_real().get_data(), im = v.get_imag().get_data();
					auto const s = v.spec();
					return apy.attr("APyCFloat")(nb::make_tuple(re.sign, im.sign),
												 nb::make_tuple(re.exp, im.exp),
												 nb::make_tuple(re.man, im.man),
												 nb::arg("exp_bits") = s.exp_bits,
												 nb::arg("man_bits") = s.man_bits,
												 nb::arg("bias") = s.bias);
				}
			},
			x);
	}

	nb::object array(std::vector<value> const& values) const {
		auto const complex = std::any_of(values.begin(), values.end(), complex_value);
		auto bits = nb::list{};
		auto signs = nb::list{};
		auto exps = nb::list{};
		auto mans = nb::list{};
		if (std::all_of(values.begin(), values.end(), [](auto const& v) { return std::holds_alternative<bool>(v); })) {
			for (auto const& v : values)
				bits.append(nb::bool_(std::get<bool>(v)));
			return nb::module_::import_("numpy").attr("asarray")(bits, nb::arg("dtype") = "bool");
		}
		for (auto const& v : values) {
			if (fixed) {
				if (complex)
					bits.append(fixed_complex(v).to_bits());
				else
					bits.append(fixed_real(v).to_bits());
			} else if (complex) {
				auto const re = float_complex(v).get_real().get_data(), im = float_complex(v).get_imag().get_data();
				signs.append(nb::make_tuple(re.sign, im.sign));
				exps.append(nb::make_tuple(re.exp, im.exp));
				mans.append(nb::make_tuple(re.man, im.man));
			} else {
				auto const d = float_real(v).get_data();
				signs.append(d.sign);
				exps.append(d.exp);
				mans.append(d.man);
			}
		}
		if (fixed)
			return apy.attr(complex ? "APyCFixedArray" : "APyFixedArray")(bits, nb::arg("int_bits") = first, nb::arg("frac_bits") = second);
		return apy.attr(complex ? "APyCFloatArray" :
								  "APyFloatArray")(signs, exps, mans, nb::arg("exp_bits") = first, nb::arg("man_bits") = second);
	}

	evaluator compile(simulation_code::finite_operation const& info) const {
		auto const op = info.operation;
		auto const type = info.type;
		auto const output = info.output_index;
		auto evaluate = evaluator{};
		if (type == operation_type::c) {
			auto v = from_python(op.attr("value"));
			evaluate = [v](auto) {
				return v;
			};
		} else if (type == operation_type::add || type == operation_type::sub || type == operation_type::addsub) {
			auto const s0 = nb::cast<int>(op.attr("in0_scale")), s1 = nb::cast<int>(op.attr("in1_scale")),
					   so = nb::cast<int>(op.attr("out0_scale"));
			auto const j = nb::cast<bool>(op.attr("mul_j"));
			auto const add = type == operation_type::add || (type == operation_type::addsub && nb::cast<bool>(op.attr("is_add")));
			evaluate = [=](auto x) {
				auto b = shift(x[1], s1);
				if (j)
					b = rotate(b);
				return shift(binary(shift(x[0], s0), b, add ? '+' : '-'), so);
			};
		} else if (type == operation_type::mul || type == operation_type::div) {
			auto const real_only = type == operation_type::div && nb::cast<std::optional<bool>>(op.attr("real_valued")).value_or(false);
			evaluate = [=](auto x) {
				return binary(real_only ? real(x[0]) : x[0], real_only ? real(x[1]) : x[1], type == operation_type::mul ? '*' : '/');
			};
		} else if (type == operation_type::cmul) {
			auto const parameter = op.attr("value");
			auto v = from_python(parameter, false);
			// Python numeric coefficients use APyTypes' numeric conversion,
			// not the quantization mode applied at an operation's output.
			if (fixed && nb::isinstance(parameter, number_type)) {
				if (complex_value(v))
					v = fixed_complex(v).cast(first, second, QuantizationMode::RND_INF, OverflowMode::WRAP);
				else
					v = fixed_real(v).cast(first, second, QuantizationMode::RND_INF, OverflowMode::WRAP);
			}
			evaluate = [=](auto x) {
				return binary(x[0], v, '*');
			};
		} else if (type == operation_type::neg)
			evaluate = [=](auto x) {
				return negate(x[0]);
			};
		else if (type == operation_type::imul)
			evaluate = [=](auto x) {
				return rotate(x[0]);
			};
		else if (type == operation_type::conj)
			evaluate = [=](auto x) {
				return complex_value(x[0]) ? join(real(x[0]), negate(imag(x[0]))) : x[0];
			};
		else if (type == operation_type::c2r)
			evaluate = [=](auto x) {
				return output == 0 ? real(x[0]) : imag(x[0]);
			};
		else if (type == operation_type::r2c)
			evaluate = [=](auto x) {
				if (truth(imag(x[0])) || truth(imag(x[1])))
					throw nb::type_error("RealToComplex requires real inputs");
				return join(x[0], x[1]);
			};
		else if (type == operation_type::select)
			evaluate = [](auto x) {
				return truth(x[0]) ? x[1] : x[2];
			};
		else if (type == operation_type::rshift || type == operation_type::lshift || type == operation_type::shift) {
			auto const amount = nb::cast<int>(op.attr("value"));
			evaluate = [=](auto x) {
				return shift(x[0], type == operation_type::lshift ? -amount : amount);
			};
		} else if (type == operation_type::mad || type == operation_type::mads) {
			auto const add = type == operation_type::mad || nb::cast<bool>(op.attr("is_add"));
			auto const accumulate = nb::cast<bool>(op.attr(type == operation_type::mad ? "do_add" : "do_addsub"));
			evaluate = [=](auto x) {
				if (type == operation_type::mad) {
					auto p = binary(x[0], x[1], '*');
					return accumulate ? binary(p, x[2], '+') : p;
				}
				// Match -b * c, including floating-point signed zeros.
				auto p = binary(!accumulate && !add ? negate(x[1]) : x[1], x[2], '*');
				return accumulate ? binary(x[0], p, add ? '+' : '-') : p;
			};
		} else if (type == operation_type::r2bfly)
			evaluate = [=](auto x) {
				return binary(x[0], x[1], output == 0 ? '+' : '-');
			};
		else if (type == operation_type::min || type == operation_type::max ||
				 (type == operation_type::cmp && !nb::hasattr(op, "comparison_type"))) {
			evaluate = [=](auto x) {
				auto const order = less_equal(x[0], x[1]);
				auto const small = type == operation_type::min || (type == operation_type::cmp && output == 0);
				return x[order == small ? 0 : 1];
			};
		} else if (nb::hasattr(op, "comparison_type")) {
			auto const predicate = comparison_type_from_symbol(nb::cast<std::string>(op.attr("comparison_type")));
			evaluate = [=](auto x) -> value {
				if (predicate == operation_type::eq)
					return equal(x[0], x[1]);
				if (predicate == operation_type::ne)
					return !equal(x[0], x[1]);
				if (predicate == operation_type::lt)
					return less_equal(x[0], x[1]) && !equal(x[0], x[1]);
				if (predicate == operation_type::le)
					return less_equal(x[0], x[1]);
				if (predicate == operation_type::gt)
					return less_equal(x[1], x[0]) && !equal(x[0], x[1]);
				return less_equal(x[1], x[0]);
			};
		} else if (type == operation_type::replacezero) {
			auto const replacement = from_python(op.attr("value"));
			auto const re = nb::cast<std::optional<bool>>(op.attr("real_valued")).value_or(false);
			evaluate = [=](auto x) {
				auto const v = re ? real(x[0]) : x[0];
				return truth(v) ? v : (re ? real(replacement) : replacement);
			};
		} else if (type == operation_type::abs && nb::cast<std::optional<bool>>(op.attr("real_valued")).value_or(false)) {
			evaluate = [=](auto x) {
				return absolute(x[0]);
			};
		}
		if (evaluate) {
			return [=](auto x) {
				return cast_output(evaluate(x));
			};
		}
		// Preserve custom operations and Python operations without an APyTypes
		// scalar equivalent (e.g. square root). Their evaluate() applies data_type.
		return [=](auto x) {
			auto inputs = nb::list{};
			for (auto const& v : x)
				inputs.append(to_python(v));
			return from_python(op.attr("evaluate_output")(output, inputs, nb::arg("data_type") = data_type));
		};
	}
};

} // namespace

struct finite_backend::implementation final {
	arithmetic math;
	std::vector<std::function<value(std::uint32_t)>> inputs;
	std::vector<evaluator> operations;
	std::vector<value> initial, delays, last;
	std::vector<std::vector<value>> saved;

	implementation(nb::object type, std::size_t count)
		: math(std::move(type))
		, inputs(count, [this](auto) { return math.zero(); }) {}
};

finite_backend::finite_backend(nb::object type, std::size_t count)
	: m_impl(std::make_unique<implementation>(std::move(type), count)) {}
finite_backend::~finite_backend() = default;

void finite_backend::initialize(simulation_code const& code) {
	auto const context = floating_context(m_impl->math.apy, m_impl->math.fixed);
	for (auto const& op : code.finite_operations)
		m_impl->operations.push_back(m_impl->math.compile(op));
	for (auto const& delay : code.delays)
		m_impl->initial.push_back(m_impl->math.from_python(delay.exact_initial_value));
	clear_state();
}

std::optional<std::size_t> finite_backend::input_length(nb::handle provider) const {
	if (PyCallable_Check(provider.ptr()) || m_impl->math.scalar(provider))
		return std::nullopt;
	return nb::len(provider);
}

void finite_backend::set_input(std::size_t index, nb::handle provider) {
	auto* const state = m_impl.get();
	auto const context = floating_context(state->math.apy, state->math.fixed);
	if (PyCallable_Check(provider.ptr())) {
		state->inputs[index] = [state, function = nb::borrow<nb::object>(provider)](auto n) {
			return state->math.from_python(function(n));
		};
	} else if (state->math.scalar(provider)) {
		auto const v = state->math.from_python(provider);
		state->inputs[index] = [v](auto) {
			return v;
		};
	} else {
		auto values = std::vector<value>{};
		for (auto const v : provider)
			values.push_back(state->math.from_python(v));
		state->inputs[index] = [values = std::move(values)](auto n) {
			return values.at(n);
		};
	}
}

void finite_backend::step(simulation_code const& code, std::uint32_t iteration, std::vector<std::size_t> const& samples,
						  bool save_results) {
	auto& s = *m_impl;
	auto const context = floating_context(s.math.apy, s.math.fixed);
	auto inputs = std::vector<value>{};
	for (std::size_t i = 0; i < samples.size(); ++i) {
		if (iteration > (std::numeric_limits<std::uint32_t>::max() - (samples[i] - 1)) / samples[i])
			throw nb::value_error("Simulation sample index overflow");
		for (std::size_t phase = 0; phase < samples[i]; ++phase)
			inputs.push_back(s.inputs[i](static_cast<std::uint32_t>(iteration * samples[i] + phase)));
	}
	auto results = std::vector<value>(code.result_keys.size() + 1, s.math.zero());
	for (std::size_t i = 0; i < code.delays.size(); ++i)
		results[code.delays[i].result_index] = s.delays[i];
	auto stack = std::vector<value>{};
	stack.reserve(code.required_stack_size);
	auto next_delays = s.delays;
	for (auto const& instruction : code.instructions) {
		switch (instruction.type) {
			case instruction_type::push_input:
				stack.push_back(inputs[instruction.index]);
				break;
			case instruction_type::push_delay:
				stack.push_back(s.delays[instruction.index]);
				break;
			case instruction_type::push_result:
				stack.push_back(results[instruction.index]);
				break;
			case instruction_type::push_constant:
				stack.push_back(s.math.zero());
				break; // unused input placeholder
			case instruction_type::finite: {
				auto const count = code.finite_operations[instruction.index].input_count;
				auto const offset = stack.size() - count;
				auto result = s.operations[instruction.index](span<value const>{count ? stack.data() + offset : nullptr, count});
				stack.resize(offset);
				stack.push_back(std::move(result));
				break;
			}
			case instruction_type::update_delay:
				next_delays[instruction.index] = stack.back();
				stack.pop_back();
				continue;
			case instruction_type::forward_value:
				break;
			default:
				throw nb::type_error("Non-APyTypes instruction in finite simulation");
		}
		results[instruction.result_index] = stack.back();
	}
	s.delays = std::move(next_delays);
	stack.resize(code.output_count);
	s.last = std::move(stack);
	if (save_results)
		s.saved.push_back(std::move(results));
}

nb::list finite_backend::outputs(std::vector<std::size_t> const& samples) const {
	auto values = nb::list{};
	auto offset = std::size_t{};
	for (auto const count : samples) {
		offset += count;
		values.append(m_impl->math.to_python(m_impl->last[offset - 1]));
	}
	return values;
}

nb::dict finite_backend::results(simulation_code const& code, result_phase_map const& phases) const {
	auto result = nb::dict{};
	if (m_impl->saved.empty())
		return result;
	auto append = [&](result_key const& key, std::vector<result_index_type> const& indices) {
		auto values = std::vector<value>{};
		for (auto const& row : m_impl->saved)
			for (auto const index : indices)
				values.push_back(row[index]);
		result[nb::cast(key)] = m_impl->math.array(values);
	};
	if (!phases.empty())
		for (auto const& [key, indices] : phases)
			append(key, indices);
	else {
		for (std::size_t i = 0; i < code.result_keys.size(); ++i)
			append(code.result_keys[i], {static_cast<result_index_type>(i)});
		for (auto const& [key, index] : code.result_aliases)
			result[nb::cast(key)] = result[nb::cast(code.result_keys[index])];
	}
	return result;
}

void finite_backend::clear_results() {
	m_impl->saved.clear();
}
void finite_backend::clear_state() {
	m_impl->delays = m_impl->initial;
}

} // namespace asic
