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
#include <nanobind/ndarray.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/string.h>
#include <variant>

namespace nb = nanobind;

namespace asic {
namespace {

using value = std::variant<bool, APyFixed, APyCFixed, APyFloat, APyCFloat, nb::int_, number>;
using evaluator = std::function<value(span<value const>)>;

bool complex_value(value const& x) {
	return std::holds_alternative<APyCFixed>(x) || std::holds_alternative<APyCFloat>(x);
}

bool truth(value const& x) {
	return std::visit(
		[](auto const& v) {
			if constexpr (std::is_same_v<std::decay_t<decltype(v)>, bool>) {
				return v;
			} else if constexpr (std::is_same_v<std::decay_t<decltype(v)>, nb::int_>) {
				return PyObject_IsTrue(v.ptr()) != 0;
			} else if constexpr (std::is_same_v<std::decay_t<decltype(v)>, number>) {
				return v != number{};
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
	if (auto const* v = std::get_if<APyFloat>(&x))
		return v->to_fixed();
	if (auto const* v = std::get_if<APyCFloat>(&x))
		return v->get_real().to_fixed();
	return APyFixed(2, 2, {apy_limb_t(std::get<bool>(x))});
}

APyCFixed fixed_complex(value const& x) {
	if (auto const* v = std::get_if<APyCFixed>(&x))
		return *v;
	if (auto const* v = std::get_if<APyCFloat>(&x))
		return join_fixed(v->get_real().to_fixed(), v->get_imag().to_fixed());
	auto const real = fixed_real(x);
	return join_fixed(real, APyFixed(real.bits(), real.int_bits()));
}

APyFixed read_fixed(nb::handle x) {
	return APyFixed(nb::cast<nb::int_>(x.attr("to_bits")()), nb::cast<int>(x.attr("int_bits")), nb::cast<int>(x.attr("frac_bits")));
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
	explicit floating_context(nb::handle apy, bool floating) {
		if (floating)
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
	bool fixed = false;
	bool force_complex = false;
	nb::object integer_value = nb::module_::import_("b_asic.simulation").attr("_integer_value");
	int first, second;
	QuantizationMode quantization;
	OverflowMode overflow;

	explicit arithmetic(nb::object type)
		: data_type(std::move(type)) {
		if (data_type.is_none())
			return;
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
		if (data_type.is_none())
			return number{};
		if (fixed) {
			if (force_complex)
				return APyCFixed(first + second, first);
			return APyFixed(first + second, first);
		}
		if (force_complex)
			return APyCFloat(first, second, (exp_t{1} << (first - 1)) - 1);
		return APyFloat(first, second, std::nullopt);
	}

	floating_context context() const {
		return floating_context(apy, !fixed && !data_type.is_none());
	}

	nb::int_ as_integer(nb::handle sample) const {
		if (PyLong_CheckExact(sample.ptr()))
			return nb::borrow<nb::int_>(sample);
		return nb::cast<nb::int_>(integer_value(sample));
	}

	APyFloat float_real(value const& x) const {
		if (auto const* v = std::get_if<APyFloat>(&x))
			return *v;
		if (auto const* v = std::get_if<APyCFloat>(&x))
			return v->get_real();
		if (auto const* v = std::get_if<APyFixed>(&x))
			return APyFloat::from_fixed(*v, first, second);
		if (auto const* v = std::get_if<APyCFixed>(&x))
			return APyFloat::from_fixed(v->get_real(), first, second);
		return APyFloat::from_double(double(std::get<bool>(x)), first, second);
	}

	APyCFloat float_complex(value const& x) const {
		if (auto const* v = std::get_if<APyCFloat>(&x))
			return *v;
		if (auto const* v = std::get_if<APyCFixed>(&x))
			return join_float(APyFloat::from_fixed(v->get_real(), first, second), APyFloat::from_fixed(v->get_imag(), first, second));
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
		if (fixed)
			return join_fixed(fixed_real(a), fixed_real(b));
		auto re = float_real(a), im = float_real(b);
		auto const r = re.spec(), i = im.spec();
		if (r.exp_bits != i.exp_bits || r.man_bits != i.man_bits || r.bias != i.bias)
			return join_float(re.cast(first, second), im.cast(first, second));
		return join_float(re, im);
	}
	value negate(value const& x) const {
		return std::visit(
			[&](auto const& v) -> value {
				if constexpr (std::is_same_v<std::decay_t<decltype(v)>, bool>)
					return negate(from_python(nb::int_(v)));
				else if constexpr (std::is_same_v<std::decay_t<decltype(v)>, nb::int_>)
					return nb::cast<nb::int_>(-v);
				else
					return -v;
			},
			x);
	}
	value rotate(value const& x) const {
		return join(negate(imag(x)), real(x));
	}

	value cast_output(value const& x) const {
		if (std::holds_alternative<bool>(x) || std::holds_alternative<nb::int_>(x) || data_type.is_none())
			return x;
		if (fixed) {
			if (auto const* v = std::get_if<APyFixed>(&x))
				return v->int_bits() == first && v->frac_bits() == second ? *v : v->cast(first, second, quantization, overflow);
			if (complex_value(x))
				return fixed_complex(x).cast(first, second, quantization, overflow);
			return fixed_real(x).cast(first, second, quantization, overflow);
		}
		auto const matches = [&](auto const& v) {
			auto const spec = v.spec();
			return spec.exp_bits == first && spec.man_bits == second && spec.bias == (exp_t{1} << (first - 1)) - 1;
		};
		if (auto const* v = std::get_if<APyFloat>(&x))
			return matches(*v) ? *v : v->cast(first, second);
		if (auto const* v = std::get_if<APyCFloat>(&x))
			return matches(*v) ? *v : v->cast(first, second, std::nullopt, std::nullopt);
		if (complex_value(x))
			return float_complex(x);
		return float_real(x);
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
		if (!amount)
			return x;
		if (auto const* v = std::get_if<APyFixed>(&x))
			return *v >> amount;
		if (auto const* v = std::get_if<APyCFixed>(&x))
			return *v >> amount;
		if (fixed)
			return complex_value(x) ? value{fixed_complex(x) >> amount} : value{fixed_real(x) >> amount};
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
		if (data_type.is_none())
			return nb::cast<number>(x);
		auto finish = [&](value v) -> value {
			if (force_complex && !complex_value(v))
				v = join(v, real(zero()));
			return fixed && quantize ? cast_output(v) : v;
		};
		if (nb::isinstance<nb::bool_>(x))
			return nb::cast<bool>(x);
		if (nb::isinstance(x, apy.attr("APyFixed")) || nb::isinstance(x, apy.attr("APyCFixed"))) {
			if (nb::isinstance(x, apy.attr("APyCFixed"))) {
				auto const re = read_fixed(x.attr("real")), im = read_fixed(x.attr("imag"));
				return finish(fixed ? value{join_fixed(re, im)} :
									  value{join_float(APyFloat::from_fixed(re, first, second), APyFloat::from_fixed(im, first, second))});
			}
			auto const re = read_fixed(x);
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
				else if constexpr (std::is_same_v<T, nb::int_>)
					return v;
				else if constexpr (std::is_same_v<T, number>)
					return nb::cast(v);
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

	evaluator compile(simulation_code::finite_operation const& info, nb::object& literal) const {
		auto const op = info.operation;
		auto const type = info.type;
		auto const output = info.output_index;
		auto evaluate = evaluator{};
		if (type == operation_type::bool2) {
			auto const table = nb::cast<unsigned>(op.attr("_boolean_truth_table"));
			return [=](auto x) -> value {
				return boolean_result(table, truth(x[0]), x.size() == 2 && truth(x[1]));
			};
		}
		if (type == operation_type::select || type == operation_type::cswap || type == operation_type::cselect ||
			type == operation_type::csemiselect) {
			// Only the data path determines how the selected value is represented.
			auto const integer = info.integer_output;
			auto const boolean = info.boolean_output;
			auto literal_value = [&](char const* name) -> value {
				if (boolean)
					return truth(from_python(op.attr(name), false));
				return integer ? value{as_integer(op.attr(name))} : from_python(op.attr(name));
			};
			if (type == operation_type::cselect) {
				auto const yes = literal_value("value0"), no = literal_value("value1");
				return [=](auto x) {
					return truth(x[0]) ? yes : no;
				};
			}
			auto selected = [this, integer, boolean](value const& v) -> value {
				if (boolean)
					return truth(v);
				return integer ? value{as_integer(to_python(v))} : cast_output(v);
			};
			if (type == operation_type::csemiselect) {
				auto const constant = literal_value("value");
				auto const on_true = nb::cast<bool>(op.attr("constant_on_true"));
				return [=](auto x) {
					return truth(x[0]) == on_true ? constant : selected(x[1]);
				};
			}
			auto const first_on_true = type == operation_type::select || output == 1;
			return [=](auto x) {
				return selected(x[truth(x[0]) == first_on_true ? 1 : 2]);
			};
		}
		if (info.integer_output || info.integer_operands) {
			// Bind integer operations before selecting the algorithm's numeric format.
			auto kernel = info.integer_output ? nb::module_::import_("b_asic.simulation").attr("_integer_kernel")(op) : nb::none();
			if (type == operation_type::c && !kernel.is_none()) {
				auto v = nb::cast<nb::int_>(kernel());
				return [v](auto) -> value {
					return v;
				};
			}
			if (info.integer_operands && nb::hasattr(op, "comparison_type")) {
				auto symbol = nb::cast<std::string>(op.attr("comparison_type"));
				int comparison;
				switch (comparison_type_from_symbol(symbol)) {
					case operation_type::lt:
						comparison = Py_LT;
						break;
					case operation_type::le:
						comparison = Py_LE;
						break;
					case operation_type::gt:
						comparison = Py_GT;
						break;
					case operation_type::ge:
						comparison = Py_GE;
						break;
					case operation_type::eq:
						comparison = Py_EQ;
						break;
					default:
						comparison = Py_NE;
						break;
				}
				return [=, integer = info.integer_output](auto x) -> value {
					auto a = as_integer(to_python(x[0])), b = as_integer(to_python(x[1]));
					int result = PyObject_RichCompareBool(a.ptr(), b.ptr(), comparison);
					if (result < 0)
						throw nb::python_error();
					return integer ? value{nb::int_(result)} : value{result != 0};
				};
			}
			auto fn = nb::object(op.attr("evaluate_output"));
			return [=, integer = info.integer_output](auto x) -> value {
				auto args = nb::list{};
				for (auto const& v : x) {
					auto arg = to_python(v);
					args.append(kernel.is_none() ? arg : as_integer(arg));
				}
				auto result = kernel.is_none() ? fn(output, args, nb::arg("data_type") = integer ? nb::none() : data_type) : kernel(*args);
				if (integer)
					return as_integer(result);
				if (nb::isinstance<nb::bool_>(result))
					return nb::cast<bool>(result);
				return from_python(result);
			};
		}
		if (data_type.is_none()) {
			// Mixed integer/double graph: retain native complex-double kernels.
			if (auto native = compile_native_operation(op, output, type))
				return [=, predicate = nb::hasattr(op, "comparison_type")](auto x) -> value {
					std::vector<number> args;
					for (auto const& v : x)
						args.push_back(std::holds_alternative<bool>(v) ? number{double(std::get<bool>(v))} : std::get<number>(v));
					auto result = native->evaluate(span<number const>{args.data(), args.size()});
					if (predicate)
						return result != number{};
					return result;
				};
			auto fn = nb::object(op.attr("evaluate_output"));
			return [=](auto x) -> value {
				auto args = nb::list{};
				for (auto const& v : x)
					args.append(to_python(v));
				return nb::cast<number>(fn(output, args));
			};
		}
		if (type == operation_type::c) {
			// Constant.evaluate chooses the literal's own word length (and bias).
			literal = op.attr("evaluate")(nb::arg("data_type") = data_type).attr("copy")();

			value v;
			if (nb::isinstance(literal, apy.attr("APyFixed")))
				v = read_fixed(literal);
			else if (nb::isinstance(literal, apy.attr("APyCFixed")))
				v = join_fixed(read_fixed(literal.attr("real")), read_fixed(literal.attr("imag")));
			else if (nb::isinstance(literal, apy.attr("APyCFloat")))
				v = join_float(read_float(literal.attr("real")), read_float(literal.attr("imag")));
			else
				v = read_float(literal);
			return [v](auto) {
				return v;
			};
		} else if (type == operation_type::addsubminmax) {
			auto const mode = operation_type_from_name(nb::cast<std::string>(op.attr("mode").attr("value")));
			auto const s0 = nb::cast<int>(op.attr("in0_scale")), s1 = nb::cast<int>(op.attr("in1_scale")),
					   so = nb::cast<int>(op.attr("out0_scale"));
			evaluate = [=](auto x) {
				if (force_complex || complex_value(x[0]) || complex_value(x[1]))
					throw nb::value_error("AddSubMinMax does not support complex numbers.");
				auto const a = shift(x[0], s0);
				auto const b = shift(x[1], s1);
				if (mode == operation_type::min)
					return shift(less_equal(a, b) ? a : b, so);
				if (mode == operation_type::max)
					return shift(less_equal(b, a) ? a : b, so);
				return shift(binary(a, b, mode == operation_type::add ? '+' : '-'), so);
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
		} else if (type == operation_type::cmul || type == operation_type::rot) {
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

// Streaming, native component arrays. Real traces acquire imaginary components
// only if necessary; immutable literals need no per-sample storage.
struct finite_trace {
	static constexpr int limb_bits = sizeof(apy_limb_t) * 8;
	nb::object literal;
	std::vector<apy_limb_t> fixed_data;
	std::vector<APyFloatData> float_data;
	std::vector<uint8_t> bool_data;
	std::vector<number> double_data;
	std::vector<int64_t> integer_data;
	std::vector<nb::int_> wide_integers;
	bool numeric = false;
	bool complex = false;

	template <typename T>
	static void write_sample(std::vector<T>& data, std::size_t index, T sample) {
		if (index == data.size())
			data.push_back(std::move(sample));
		else
			data.at(index) = std::move(sample);
	}

	template <typename T>
	void prepare(std::vector<T>& data, std::size_t index, std::size_t capacity, std::size_t width, bool new_complex) {
		auto size = trace_size(capacity, width);
		if (complex || new_complex)
			size = trace_size(size, 2);
		if (new_complex && !complex) {
			std::vector<T> grown(size);
			for (std::size_t i = 0; i < index; ++i)
				std::copy_n(data.begin() + i * width, width, grown.begin() + 2 * i * width);
			data.swap(grown);
			complex = true;
		} else if (data.size() < size)
			data.resize(size);
	}

	void write_numeric(arithmetic const& math, value const& x, std::size_t index, std::size_t capacity) {
		if (math.fixed) {
			auto const limbs = (std::size_t(math.first + math.second) + limb_bits - 1) / limb_bits;
			prepare(fixed_data, index, capacity, limbs, complex_value(x));
			auto dst = fixed_data.begin() + index * limbs * (complex ? 2 : 1);
			if (auto const* v = std::get_if<APyCFixed>(&x))
				v->copy_n_to(dst, 2 * limbs);
			else {
				std::get<APyFixed>(x).copy_n_to(dst, limbs);
				if (complex)
					std::fill_n(dst + limbs, limbs, 0);
			}
		} else {
			prepare(float_data, index, capacity, 1, complex_value(x));
			auto dst = float_data.begin() + index * (complex ? 2 : 1);
			if (auto const* v = std::get_if<APyCFloat>(&x))
				v->copy_n_to(dst, 2);
			else {
				*dst = std::get<APyFloat>(x).get_data();
				if (complex)
					dst[1] = {};
			}
		}
	}

	void write(arithmetic const& math, value const& x, std::size_t index, std::size_t capacity) {
		if (auto integer = std::get_if<nb::int_>(&x)) {
			int overflow = 0;
			auto small = PyLong_AsLongLongAndOverflow(integer->ptr(), &overflow);
			if (!overflow && wide_integers.empty()) {
				write_sample(integer_data, index, static_cast<int64_t>(small));
			} else {
				if (wide_integers.empty()) {
					for (auto prior : integer_data)
						wide_integers.emplace_back(prior);
					integer_data.clear();
				}
				write_sample(wide_integers, index, *integer);
			}
			return;
		}
		if (math.data_type.is_none()) {
			write_sample(double_data, index, std::holds_alternative<bool>(x) ? number{double(std::get<bool>(x))} : std::get<number>(x));
			return;
		}
		auto boolean_value = [&](bool b) {
			return math.cast_output(math.real(value{b}));
		};
		if (auto const* b = std::get_if<bool>(&x)) {
			if (!numeric) {
				if (bool_data.size() < capacity)
					bool_data.resize(capacity);
				bool_data[index] = *b;
			} else
				write_numeric(math, boolean_value(*b), index, capacity);
			return;
		}
		if (!numeric) {
			for (std::size_t i = 0; i < index; ++i)
				write_numeric(math, boolean_value(bool_data[i]), i, capacity);
			bool_data.clear();
			numeric = true;
		}
		write_numeric(math, x, index, capacity);
	}

	nb::object snapshot(arithmetic const& math, std::size_t count) const {
		if (!wide_integers.empty()) {
			auto items = nb::list{};
			for (std::size_t i = 0; i < count; ++i)
				items.append(wide_integers.at(i));
			return nb::module_::import_("numpy").attr("array")(items, nb::arg("dtype") = "object");
		}
		if (!integer_data.empty())
			return numpy_snapshot(integer_data, count);
		if (!double_data.empty())
			return numpy_snapshot(double_data, count);
		if (literal.is_valid())
			return math.apy.attr("full")(nb::make_tuple(count), literal);
		if (!numeric)
			return numpy_snapshot(std::vector<uint8_t>(bool_data.begin(), bool_data.begin() + count), count).attr("view")("bool");
		auto const components = complex ? 2u : 1u;
		if (math.fixed) {
			auto cls = math.apy.attr(complex ? "APyCFixedArray" : "APyFixedArray");
			auto const bits = math.first + math.second;
			nb::object patterns;
			if (bits <= limb_bits)
				patterns = numpy_snapshot(
					std::vector<apy_limb_t>(fixed_data.begin(), fixed_data.begin() + count * components), count, complex);
			else {
				// Wide fixed point needs Python integers, not a conversion through double.
				auto parts = nb::list{};
				auto scalar = APyFixed(bits, math.first);
				auto const limbs = scalar.read_data().size();
				auto it = fixed_data.begin();
				auto next = [&]() {
					scalar.copy_n_from(it, limbs);
					it += limbs;
					return scalar.to_bits();
				};
				for (std::size_t i = 0; i < count; ++i) {
					auto re = next();
					if (complex)
						parts.append(nb::make_tuple(re, next()));
					else
						parts.append(re);
				}
				patterns = std::move(parts);
			}
			return cls(patterns, nb::arg("int_bits") = math.first, nb::arg("frac_bits") = math.second);
		}
		// Transfer component fields in bulk, including NaNs, signed zeros and wide mantissas.
		auto const size = count * components;
		std::vector<uint64_t> signs(size), exps(size), mans(size);
		for (std::size_t i = 0; i < size; ++i) {
			signs[i] = float_data[i].sign;
			exps[i] = float_data[i].exp;
			mans[i] = float_data[i].man;
		}
		return math.apy.attr(complex ? "APyCFloatArray" : "APyFloatArray")(numpy_snapshot(std::move(signs), count, complex),
																		   numpy_snapshot(std::move(exps), count, complex),
																		   numpy_snapshot(std::move(mans), count, complex),
																		   nb::arg("exp_bits") = math.first,
																		   nb::arg("man_bits") = math.second);
	}
};

} // namespace

struct finite_backend::implementation final {
	arithmetic math;
	std::vector<std::function<value(std::uint32_t)>> inputs;
	std::vector<input_kind> input_kinds;
	std::vector<evaluator> operations;
	std::vector<value> initial, delays, last;
	std::vector<finite_trace> traces;
	std::vector<std::optional<value>> phase_constants;
	std::vector<value> scratch;

	implementation(nb::object type, std::vector<input_kind> kinds)
		: math(std::move(type))
		, input_kinds(std::move(kinds)) {
		for (auto kind : input_kinds) {
			auto zero = kind == input_kind::integer ? value{nb::int_(0)} : kind == input_kind::boolean ? value{false} : math.zero();
			inputs.emplace_back([zero](auto) { return zero; });
		}
	}

	std::function<value(std::uint32_t)> prepare_input(nb::handle provider, input_kind kind);
};

finite_backend::finite_backend(nb::object type, std::vector<input_kind> input_kinds)
	: m_impl(std::make_unique<implementation>(std::move(type), std::move(input_kinds))) {}
finite_backend::~finite_backend() = default;

void finite_backend::initialize(simulation_code const& code, trace_plan const& traces) {
	auto const context = m_impl->math.context();
	std::vector<nb::object> literals(code.finite_operations.size());
	for (std::size_t i = 0; i < literals.size(); ++i)
		m_impl->operations.push_back(m_impl->math.compile(code.finite_operations[i], literals[i]));
	std::vector<nb::object> sources(code.result_keys.size());
	for (auto const& op : code.instructions)
		if (op.type == instruction_type::finite && literals[op.index].is_valid())
			sources.at(op.result_index) = literals[op.index];
	m_impl->phase_constants.resize(sources.size());
	for (auto const& trace : traces) {
		auto& history = m_impl->traces.emplace_back();
		if (trace.literal || trace.phases.size() == 1)
			history.literal = sources.at(trace.phases.front());
		if (!history.literal.is_valid())
			for (auto phase : trace.phases) {
				auto const& literal = sources[phase];
				if (literal.is_valid() && !m_impl->phase_constants[phase])
					m_impl->phase_constants[phase] = m_impl->math.from_python(literal);
			}
	}
	m_impl->scratch.resize(code.result_keys.size() + 1, m_impl->math.zero());
	for (auto const& delay : code.delays)
		m_impl->initial.push_back(code.integer_results[delay.result_index] ? value{m_impl->math.as_integer(delay.exact_initial_value)} :
																			 m_impl->math.from_python(delay.exact_initial_value));
	clear_state();
}

std::optional<std::size_t> finite_backend::input_length(nb::handle provider) const {
	if (PyCallable_Check(provider.ptr()) || m_impl->math.scalar(provider))
		return std::nullopt;
	return nb::len(provider);
}

std::function<value(std::uint32_t)> finite_backend::implementation::prepare_input(nb::handle provider, input_kind kind) {
	auto convert = [this, kind](nb::handle sample) -> value {
		if (kind == input_kind::boolean) {
			int truth_value = PyObject_IsTrue(sample.ptr());
			if (truth_value < 0)
				throw nb::python_error();
			return truth_value != 0;
		}
		return kind == input_kind::integer ? value{math.as_integer(sample)} : math.from_python(sample);
	};
	if (PyCallable_Check(provider.ptr())) {
		return [convert, function = nb::borrow<nb::object>(provider)](auto n) {
			return convert(function(n));
		};
	} else if (math.scalar(provider)) {
		return [v = convert(provider)](auto) {
			return v;
		};
	} else {
		auto values = std::vector<value>{};
		for (auto const v : provider)
			values.push_back(convert(v));
		return [values = std::move(values)](auto n) {
			return values.at(n);
		};
	}
}

void finite_backend::set_inputs(input_replacements const& replacements) {
	auto const context = m_impl->math.context();
	decltype(m_impl->inputs) prepared;
	for (auto const& replacement : replacements)
		prepared.push_back(m_impl->prepare_input(replacement.second, m_impl->input_kinds[replacement.first]));
	for (std::size_t i = 0; i < replacements.size(); ++i)
		m_impl->inputs[replacements[i].first] = std::move(prepared[i]);
}

void finite_backend::step(simulation_code const& code, std::uint32_t iteration, std::vector<std::size_t> const& samples, bool save_results,
						  trace_plan const& traces, std::size_t const& saved, std::size_t capacity) {
	auto& s = *m_impl;
	auto const context = s.math.context();
	auto inputs = std::vector<value>{};
	for (std::size_t i = 0; i < samples.size(); ++i) {
		if (iteration > (std::numeric_limits<std::uint32_t>::max() - (samples[i] - 1)) / samples[i])
			throw nb::value_error("Simulation sample index overflow");
		for (std::size_t phase = 0; phase < samples[i]; ++phase)
			inputs.push_back(s.inputs[i](static_cast<std::uint32_t>(iteration * samples[i] + phase)));
	}
	auto& results = s.scratch;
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
				if (code.integer_results[code.delays[instruction.index].result_index])
					next_delays[instruction.index] = s.math.as_integer(s.math.to_python(stack.back()));
				else
					next_delays[instruction.index] = s.math.cast_output(stack.back());
				stack.pop_back();
				continue;
			case instruction_type::forward_value:
				if (code.integer_results[instruction.result_index] && !std::holds_alternative<nb::int_>(stack.back()))
					stack.back() = s.math.as_integer(s.math.to_python(stack.back()));
				break;
			default:
				throw nb::type_error("Non-APyTypes instruction in finite simulation");
		}
		results[instruction.result_index] = stack.back();
	}
	if (save_results) {
		for (std::size_t i = 0; i < traces.size(); ++i) {
			auto& history = s.traces[i];
			if (history.literal.is_valid())
				continue;
			auto const& phases = traces[i].phases;
			auto const end = trace_size(std::max(capacity, saved + 1), phases.size());
			auto pos = saved * phases.size();
			for (auto phase : phases) {
				auto const& literal = s.phase_constants[phase];
				// Expansion represents padding with a numeric zero even on a logic signal.
				if (literal && !history.numeric && !truth(*literal) &&
					std::any_of(phases.begin(), phases.end(), [&](auto j) { return std::holds_alternative<bool>(results[j]); }))
					history.write(s.math, false, pos++, end);
				else
					history.write(s.math, literal ? *literal : results[phase], pos++, end);
			}
		}
	}
	s.delays = std::move(next_delays);
	stack.resize(code.output_count);
	s.last = std::move(stack);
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

nb::dict finite_backend::results(trace_plan const& traces, std::size_t saved) const {
	auto result = nb::dict{};
	if (saved)
		for (std::size_t i = 0; i < traces.size(); ++i) {
			auto const& trace = traces[i];
			auto arr = m_impl->traces[i].snapshot(m_impl->math, saved * trace.phases.size());
			for (std::size_t k = 0; k < trace.keys.size(); ++k)
				result[nb::cast(trace.keys[k])] = k == 0 ? arr : arr.attr("copy")();
		}
	return result;
}

void finite_backend::clear_results() {
	for (auto& trace : m_impl->traces) {
		auto literal = std::move(trace.literal);
		trace = finite_trace{};
		trace.literal = std::move(literal);
	}
}
void finite_backend::clear_state() {
	m_impl->delays = m_impl->initial;
}

} // namespace asic
