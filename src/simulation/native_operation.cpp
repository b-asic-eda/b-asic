#include "native_operation.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

namespace asic {

namespace {

using evaluator = std::function<number(span<number const>)>;
constexpr auto infinity = std::numeric_limits<double>::infinity();
constexpr auto imaginary_unit = number{0, 1};

void require_real(number a, number b, char const* message) {
	if (a.imag() != 0 || b.imag() != 0) {
		throw nb::value_error(message);
	}
}

// Keep the arithmetic order of the Python Winograd implementations.
number winograd3(span<number const> x, std::size_t output) {
	auto const s0 = x[1] + x[2];
	auto const s1 = x[1] - x[2];
	auto const s2 = s0 + x[0];
	auto const m0 = -1.5 * s0;
	auto const m1 = number{0, std::sin(-2 * std::acos(-1.0) / 3)} * s1;
	auto const s3 = s2 + m0;
	return std::array<number, 3>{s2, s3 + m1, s3 - m1}[output];
}

number winograd5(span<number const> x, std::size_t output) {
	auto const u = 2 * std::acos(-1.0) / 5;
	auto const a1 = x[1] + x[4];
	auto const a2 = x[1] - x[4];
	auto const a3 = x[2] + x[3];
	auto const a4 = x[2] - x[3];
	auto const a5 = a1 + a3;
	auto const a6 = a1 - a3;
	auto const a7 = x[0] + a5;
	auto const a8 = x[0] - 0.25 * a5;
	auto const a9 = a4 - a2;
	auto const m2 = ((std::cos(u) - std::cos(2 * u)) / 2) * a6;
	auto const m3 = number{0, std::sin(u)} * a9;
	auto const m4 = number{0, std::sin(u) + std::sin(2 * u)} * a4;
	auto const m5 = number{0, std::sin(u) - std::sin(2 * u)} * a2;
	auto const a10 = a8 + m2;
	auto const a11 = a8 - m2;
	auto const a13 = m5 + m3;
	auto const a12 = m4 - m3;
	return std::array<number, 5>{a7, a10 - a12, a11 + a13, a11 - a13, a10 + a12}[output];
}

number winograd7(span<number const> x, std::size_t output) {
	auto const u = -2 * std::acos(-1.0) / 7;
	auto const c70 = -((std::cos(u) + std::cos(2 * u) + std::cos(3 * u)) / 3 - 1);
	auto const c71 = (2 * std::cos(u) - std::cos(2 * u) - std::cos(3 * u)) / 3;
	auto const c72 = (std::cos(u) - 2 * std::cos(2 * u) + std::cos(3 * u)) / 3;
	auto const c73 = (std::cos(u) + std::cos(2 * u) - 2 * std::cos(3 * u)) / 3;
	auto const c74 = -((std::sin(u) + std::sin(2 * u) - std::sin(3 * u)) / 3);
	auto const c76 = -((2 * std::sin(u) - std::sin(2 * u) + std::sin(3 * u)) / 3);
	auto const c77 = (std::sin(u) - 2 * std::sin(2 * u) - std::sin(3 * u)) / 3;
	auto const c78 = -((std::sin(u) + std::sin(2 * u) + 2 * std::sin(3 * u)) / 3);
	auto const s1 = x[6] + x[1];
	auto const s2 = x[6] - x[1];
	auto const s3 = x[4] + x[3];
	auto const s4 = x[4] - x[3];
	auto const s5 = x[2] + x[5];
	auto const s6 = x[2] - x[5];
	auto const s7 = s1 + s3;
	auto const s10 = s1 - s3;
	auto const s11 = s3 - s5;
	auto const s12 = s1 - s5;
	auto const s15 = s4 + s2;
	auto const s13 = s4 - s2;
	auto const s17 = s2 + s6;
	auto const s16 = s4 - s6;
	auto const s8 = s7 + s5;
	auto const s9 = s8 + x[0];
	auto const s14 = s13 + s6;
	auto const m1 = c70 * s8;
	auto const m2 = c71 * s10;
	auto const m3 = c72 * s11;
	auto const m4 = c73 * s12;
	auto const m5 = number{0, c74} * s14;
	auto const m6 = number{0, c76} * s15;
	auto const m7 = number{0, c77} * s16;
	auto const m8 = number{0, c78} * s17;
	auto const s18 = s9 - m1;
	auto const s27 = m5 + m6;
	auto const s25 = m5 - m6;
	auto const s29 = m5 + m7;
	auto const s26 = s25 - m7;
	auto const s19 = s18 + m2;
	auto const s21 = s18 - m2;
	auto const s20 = s19 + m3;
	auto const s23 = s18 - m3;
	auto const s30 = s29 + m8;
	auto const s28 = s27 - m8;
	auto const s22 = s21 + m4;
	auto const s24 = s23 - m4;
	return std::array<number, 7>{s9, s20 - s26, s22 - s28, s24 + s30, s24 - s30, s22 + s28, s20 + s26}[output];
}

} // namespace

std::optional<native_operation> compile_native_operation(nb::handle op, std::size_t output, operation_type type) {
	auto evaluate = evaluator{};
	if (type == operation_type::c || type == operation_type::cmul || type == operation_type::rot) {
		auto const coefficient = nb::cast<number>(op.attr("value"));
		evaluate = [=](auto x) {
			return type == operation_type::c ? coefficient : x[0] * coefficient;
		};
	} else if (type == operation_type::mul) {
		evaluate = [](auto x) {
			return x[0] * x[1];
		};
	} else if (type == operation_type::min || type == operation_type::max) {
		evaluate = [=](auto x) -> number {
			require_real(x[0], x[1], "Min and Max require real values");
			return type == operation_type::min ? std::min(x[0].real(), x[1].real()) : std::max(x[0].real(), x[1].real());
		};
	} else if (type == operation_type::conj) {
		evaluate = [](auto x) {
			return std::conj(x[0]);
		};
	} else if (type == operation_type::r2bfly) {
		evaluate = [=](auto x) {
			return output == 0 ? x[0] + x[1] : x[0] - x[1];
		};
	} else if (type == operation_type::neg) {
		evaluate = [](auto x) {
			return -x[0];
		};
	} else if (type == operation_type::imul) {
		evaluate = [](auto x) {
			return x[0] * imaginary_unit;
		};
	} else if (type == operation_type::addsubminmax) {
		auto const mode = operation_type_from_name(nb::cast<std::string>(op.attr("mode").attr("value")));
		auto const scale0 = std::pow(2.0, nb::cast<int>(op.attr("in0_scale")));
		auto const scale1 = std::pow(2.0, nb::cast<int>(op.attr("in1_scale")));
		auto const scale_out = std::pow(2.0, nb::cast<int>(op.attr("out0_scale")));
		evaluate = [=](auto x) -> number {
			require_real(x[0], x[1], "AddSubMinMax does not support complex numbers.");
			auto const a = x[0].real() / scale0;
			auto const b = x[1].real() / scale1;
			if (mode == operation_type::min)
				return std::min(a, b) / scale_out;
			if (mode == operation_type::max)
				return std::max(a, b) / scale_out;
			return (mode == operation_type::add ? a + b : a - b) / scale_out;
		};
	} else if (type == operation_type::add || type == operation_type::sub || type == operation_type::addsub) {
		auto const scale0 = std::pow(2.0, nb::cast<int>(op.attr("in0_scale")));
		auto const scale1 = std::pow(2.0, nb::cast<int>(op.attr("in1_scale")));
		auto const scale_out = std::pow(2.0, nb::cast<int>(op.attr("out0_scale")));
		auto const mul_j = nb::cast<bool>(op.attr("mul_j"));
		auto const is_add = type == operation_type::add || (type == operation_type::addsub && nb::cast<bool>(op.attr("is_add")));
		evaluate = [=](auto x) {
			auto const a = x[0] / scale0;
			auto const b = mul_j ? (x[1] / scale1) * imaginary_unit : x[1] / scale1;
			return (is_add ? a + b : a - b) / scale_out;
		};
	} else if (type == operation_type::replacezeroind || type == operation_type::saferec || type == operation_type::saferecind) {
		auto const real_valued = nb::cast<std::optional<bool>>(op.attr("real_valued")).value_or(false);
		evaluate = [=](auto x) -> number {
			auto const a = real_valued ? number{x[0].real()} : x[0];
			if (a == number{})
				return 1.0;
			if (output == 1)
				return 0.0;
			return type == operation_type::replacezeroind ? a : 1.0 / a;
		};
	} else if (type == operation_type::div || type == operation_type::sqrt || type == operation_type::abs || type == operation_type::rec ||
			   type == operation_type::recsqrt || type == operation_type::replacezero) {
		auto const real_valued = nb::cast<std::optional<bool>>(op.attr("real_valued")).value_or(false);
		auto const value = type == operation_type::replacezero ? nb::cast<number>(op.attr("value")) : number{};
		evaluate = [=](auto x) -> number {
			auto const a = real_valued ? number{x[0].real()} : x[0];
			if (type == operation_type::div) {
				auto const b = real_valued ? number{x[1].real()} : x[1];
				return b == number{} ? number{infinity} : a / b;
			}
			if (type == operation_type::sqrt) {
				return real_valued ? number{std::sqrt(a.real())} : std::sqrt(a);
			}
			if (type == operation_type::abs) {
				return std::abs(a);
			}
			if (type == operation_type::replacezero) {
				return a == number{} ? (real_valued ? number{value.real()} : value) : a;
			}
			if (a == number{}) {
				return infinity;
			}
			return type == operation_type::rec ? 1.0 / a : std::pow(a, -0.5);
		};
	} else if (type == operation_type::rshift || type == operation_type::lshift || type == operation_type::shift) {
		auto const value = nb::cast<int>(op.attr("value"));
		auto const scale = std::pow(2.0, type == operation_type::lshift ? double(value) : -double(value));
		auto const divisor = std::pow(2.0, value);
		if (type == operation_type::shift) {
			evaluate = [=](auto x) {
				return x[0] / divisor;
			};
		} else {
			evaluate = [=](auto x) {
				return x[0] * scale;
			};
		}
	} else if (type == operation_type::mad) {
		auto const do_add = nb::cast<bool>(op.attr("do_add"));
		evaluate = [=](auto x) {
			return do_add ? x[0] * x[1] + x[2] : x[0] * x[1];
		};
	} else if (type == operation_type::mads) {
		auto const is_add = nb::cast<bool>(op.attr("is_add"));
		auto const do_addsub = nb::cast<bool>(op.attr("do_addsub"));
		evaluate = [=](auto x) {
			auto const product = x[1] * x[2];
			return do_addsub ? (is_add ? x[0] + product : x[0] - product) : (is_add ? product : -product);
		};
	} else if (type == operation_type::cmp && !nb::hasattr(op, "comparison_type")) {
		evaluate = [=](auto x) {
			require_real(x[0], x[1], "core_operations.Comparator does not support complex numbers.");
			return x[(x[0].real() <= x[1].real()) ? output : 1 - output];
		};
	} else if (type == operation_type::copysign) {
		evaluate = [](auto x) -> number {
			require_real(x[0], x[1], "core_operations.CopySign does not support complex numbers.");
			return std::copysign(x[0].real(), x[1].real());
		};
	} else if (type == operation_type::hypot) {
		evaluate = [](auto x) -> number {
			require_real(x[0], x[1], "core_operations.Hypot does not support complex numbers.");
			return std::hypot(x[0].real(), x[1].real());
		};
	} else if (type == operation_type::rechypot) {
		evaluate = [](auto x) -> number {
			require_real(x[0], x[1], "core_operations.ReciprocalHypot does not support complex numbers.");
			auto const a = x[0].real();
			auto const b = x[1].real();
			auto const norm = std::hypot(a, b);
			// A finite pair can overflow the norm while its reciprocal still fits.
			if (std::isinf(norm)) {
				return 0.5 / std::hypot(0.5 * a, 0.5 * b);
			}
			return norm == 0 ? infinity : 1.0 / norm;
		};
	} else if (nb::hasattr(op, "comparison_type") &&
			   (type == operation_type::cmp || type == operation_type::lt || type == operation_type::le || type == operation_type::gt ||
				type == operation_type::ge || type == operation_type::eq || type == operation_type::ne)) {
		auto const predicate = comparison_type_from_symbol(nb::cast<std::string>(op.attr("comparison_type")));
		evaluate = [=](auto x) -> number {
			if (predicate == operation_type::eq) {
				return double(x[0] == x[1]);
			}
			if (predicate == operation_type::ne) {
				return double(x[0] != x[1]);
			}
			require_real(x[0], x[1], "Ordered comparisons do not support complex values");
			auto const a = x[0].real();
			auto const b = x[1].real();
			if (predicate == operation_type::lt) {
				return double(a < b);
			}
			if (predicate == operation_type::le) {
				return double(a <= b);
			}
			if (predicate == operation_type::gt) {
				return double(a > b);
			}
			return double(a >= b);
		};
	} else if (type == operation_type::bool2) {
		auto const table = nb::cast<unsigned>(op.attr("_boolean_truth_table"));
		evaluate = [=](auto x) -> number {
			return boolean_result(table, x[0] != number{}, x.size() == 2 && x[1] != number{}) ? 1.0 : 0.0;
		};
	} else if (type == operation_type::select) {
		evaluate = [](auto x) {
			return x[0] != number{} ? x[1] : x[2];
		};
	} else if (type == operation_type::cselect) {
		auto const yes = nb::cast<number>(op.attr("value0"));
		auto const no = nb::cast<number>(op.attr("value1"));
		evaluate = [=](auto x) {
			return x[0] != number{} ? yes : no;
		};
	} else if (type == operation_type::csemiselect) {
		auto const value = nb::cast<number>(op.attr("value"));
		auto const on_true = nb::cast<bool>(op.attr("constant_on_true"));
		evaluate = [=](auto x) {
			return (x[0] != number{}) == on_true ? value : x[1];
		};
	} else if (type == operation_type::cswap) {
		evaluate = [=](auto x) {
			return x[x[0] != number{} ? 2 - output : 1 + output];
		};
	} else if (type == operation_type::c2r) {
		evaluate = [=](auto x) -> number {
			return output == 0 ? x[0].real() : x[0].imag();
		};
	} else if (type == operation_type::r2c) {
		evaluate = [](auto x) {
			if (x[0].imag() != 0 || x[1].imag() != 0) {
				throw nb::type_error("RealToComplex requires real inputs");
			}
			return number{x[0].real(), x[1].real()};
		};
	} else if (type == operation_type::r2difbfly || type == operation_type::r2ditbfly || type == operation_type::r2tfbfly) {
		auto const w0 = type == operation_type::r2tfbfly ? nb::cast<number>(op.attr("w0")) : nb::cast<number>(op.attr("w"));
		auto const w1 = type == operation_type::r2tfbfly ? nb::cast<number>(op.attr("w1")) : w0;
		evaluate = [=](auto x) {
			if (type == operation_type::r2ditbfly) {
				auto const b = w0 * x[1];
				return output == 0 ? x[0] + b : x[0] - b;
			}
			if (output == 0) {
				return type == operation_type::r2tfbfly ? w0 * (x[0] + x[1]) : x[0] + x[1];
			}
			return w1 * (x[0] - x[1]);
		};
	} else if (type == operation_type::r4bfly) {
		evaluate = [=](auto x) {
			auto const s0 = x[0] + x[2];
			auto const s1 = x[1] + x[3];
			auto const s2 = x[0] - x[2];
			auto const s3 = imaginary_unit * (x[3] - x[1]);
			return std::array<number, 4>{s0 + s1, s2 + s3, s0 - s1, s2 - s3}[output];
		};
	} else if (type == operation_type::r3win) {
		evaluate = [=](auto x) {
			return winograd3(x, output);
		};
	} else if (type == operation_type::r5win) {
		evaluate = [=](auto x) {
			return winograd5(x, output);
		};
	} else if (type == operation_type::r7win) {
		evaluate = [=](auto x) {
			return winograd7(x, output);
		};
	} else if (type == operation_type::sym2p || type == operation_type::ser2p || type == operation_type::par2p ||
			   type == operation_type::rfs3p || type == operation_type::rfp3p) {
		auto const value = nb::cast<number>(op.attr("value"));
		evaluate = [=](auto x) {
			auto const a = x[0];
			auto const b = x[1];
			if (type == operation_type::sym2p) {
				auto const tmp = value * (b - a);
				return output == 0 ? b + tmp : a + tmp;
			}
			if (type == operation_type::ser2p) {
				auto const s = a + b;
				auto const y0 = a - value * s;
				return output == 0 ? y0 : -(s + y0);
			}
			if (type == operation_type::par2p) {
				auto const s = b - a;
				auto const y1 = b - value * s;
				return output == 0 ? y1 + s : y1;
			}
			auto const c = x[2];
			if (type == operation_type::rfs3p) {
				auto const s = a + c;
				if (output == 1) {
					return -s;
				}
				auto const y0 = a - value * (b + s);
				return output == 0 ? y0 : -(y0 + b);
			}
			auto const product = value * (a - c);
			auto const y1 = c + product;
			return std::array<number, 3>{y1 + b - a, y1, b + product}[output];
		};
	} else if (type == operation_type::ser3p || type == operation_type::par3p) {
		auto const values = nb::cast<std::array<number, 2>>(op.attr("value"));
		evaluate = [=](auto x) {
			if (type == operation_type::ser3p) {
				auto const s = x[0] + x[1] + x[2];
				auto const y0 = x[0] - values[0] * s;
				auto const y1 = x[1] - values[1] * s;
				return std::array<number, 3>{y0, y1, -(y0 + y1 + s)}[output];
			}
			auto const difference0 = x[2] - x[0];
			auto const difference1 = x[2] - x[1];
			auto const y2 = x[2] - values[0] * difference0 - values[1] * difference1;
			return std::array<number, 3>{y2 + difference0, y2 + difference1, y2}[output];
		};
	} else if (type == operation_type::ser4p || type == operation_type::par4p) {
		auto const values = nb::cast<std::array<number, 3>>(op.attr("value"));
		evaluate = [=](auto x) {
			if (type == operation_type::ser4p) {
				auto const s = (x[0] + x[1]) + (x[2] + x[3]);
				auto const y0 = x[0] - values[0] * s;
				auto const y1 = x[1] - values[1] * s;
				auto const y2 = x[2] - values[2] * s;
				return std::array<number, 4>{y0, y1, y2, -((y0 + y1) + (y2 + s))}[output];
			}
			auto const d0 = x[3] - x[0];
			auto const d1 = x[3] - x[1];
			auto const d2 = x[3] - x[2];
			auto const y3 = (x[3] - values[0] * d0) - (values[1] * d1 + values[2] * d2);
			return std::array<number, 4>{y3 + d0, y3 + d1, y3 + d2, y3}[output];
		};
	} else {
		return std::nullopt;
	}
	return native_operation{std::move(evaluate), nb::cast<std::size_t>(op.attr("input_count")), type};
}

} // namespace asic
