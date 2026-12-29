#ifndef ASIC_SIMULATION_OPERATION_TYPE_HPP
#define ASIC_SIMULATION_OPERATION_TYPE_HPP

#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace asic {

// One registry for Python operation names, enum values, and debug labels.
// Keep graph operation types separate from the stack machine's instructions:
// one operation can emit multiple instructions (e.g. r2bfly emits add/sub).
// clang-format off
#define ASIC_OPERATION_TYPES(X) \
	X(c) X(add) X(sub) X(addsub) X(addsubminmax) X(mul) X(div) X(min) X(max) \
	X(sqrt) X(conj) X(abs) X(cmul) X(neg) X(imul) X(rec) X(recsqrt) \
	X(rshift) X(lshift) X(shift) X(mad) X(mads) X(cmp) X(copysign) X(hypot) X(rechypot) \
	X(lt) X(le) X(gt) X(ge) X(eq) X(ne) X(select) X(cselect) X(csemiselect) X(cswap) \
	X(replacezero) X(replacezeroind) X(saferec) X(saferecind) \
	X(c2r) X(r2c) X(rot) X(r2bfly) X(r2difbfly) X(r2ditbfly) X(r2tfbfly) \
	X(r4bfly) X(r3win) X(r5win) X(r7win) \
	X(sym2p) X(ser2p) X(par2p) X(rfs3p) X(rfp3p) X(ser3p) X(par3p) \
	X(ser4p) X(par4p) \
	X(in) X(out) X(read) X(write) X(t) X(sfg) X(probe) X(sink) X(dontcare) X(bool2)

enum class operation_type : std::uint8_t {
	unknown,
#define ASIC_OPERATION_ENUM(name) name,
	ASIC_OPERATION_TYPES(ASIC_OPERATION_ENUM)
#undef ASIC_OPERATION_ENUM
};

[[nodiscard]] inline operation_type operation_type_from_name(std::string_view name) {
	static auto const types = std::unordered_map<std::string_view, operation_type>{
#define ASIC_OPERATION_ENTRY(name) {#name, operation_type::name},
		ASIC_OPERATION_TYPES(ASIC_OPERATION_ENTRY)
#undef ASIC_OPERATION_ENTRY
	};
	auto const found = types.find(name);
	// Unrecognised operations remain eligible for Python evaluation.
	return found == types.end() ? operation_type::unknown : found->second;
}

[[nodiscard]] inline constexpr std::string_view operation_type_name(operation_type type) noexcept {
	switch (type) {
#define ASIC_OPERATION_CASE(name) case operation_type::name: return #name;
		ASIC_OPERATION_TYPES(ASIC_OPERATION_CASE)
#undef ASIC_OPERATION_CASE
		case operation_type::unknown: return "unknown";
	}
	return "unknown";
}
#undef ASIC_OPERATION_TYPES

// The truth table is indexed by the two input bits, with input zero as MSB.
[[nodiscard]] inline constexpr bool boolean_result(unsigned table, bool a, bool b) noexcept {
	return (table >> (2 * a + b)) & 1u;
}
// clang-format on

// Generic Comparison and the named comparison operations share these values.
[[nodiscard]] inline operation_type comparison_type_from_symbol(std::string_view symbol) {
	if (symbol == "<")
		return operation_type::lt;
	if (symbol == "<=")
		return operation_type::le;
	if (symbol == ">")
		return operation_type::gt;
	if (symbol == ">=")
		return operation_type::ge;
	if (symbol == "==")
		return operation_type::eq;
	if (symbol == "!=")
		return operation_type::ne;
	throw std::invalid_argument("Unknown comparison predicate");
}

} // namespace asic

#endif // ASIC_SIMULATION_OPERATION_TYPE_HPP
