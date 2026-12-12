#ifndef ASIC_SIMULATION_INSTRUCTION_HPP
#define ASIC_SIMULATION_INSTRUCTION_HPP

#include "../number.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace asic {

enum class instruction_type : std::uint8_t {
	push_input,    // push(inputs[index])
	push_result,   // push(results[index])
	push_delay,    // push(delays[index])
	push_constant, // push(value)
	// Direct double precision arithmetic. Scaled add/sub use native evaluators.
	add,          // rhs=pop(), lhs=pop(), push(lhs + rhs)
	sub,          // rhs=pop(), lhs=pop(), push(lhs - rhs)
	mul,          // rhs=pop(), lhs=pop(), push(lhs * rhs)
	div,          // rhs=pop(), lhs=pop(), push(lhs / rhs)
	min,          // rhs=pop(), lhs=pop(), push(min(lhs, rhs))
	max,          // rhs=pop(), lhs=pop(), push(max(lhs, rhs))
	sqrt,         // push(sqrt(pop()))
	conj,         // push(conj(pop()))
	abs,          // push(abs(pop()))
	cmul,         // push(pop() * value)
	update_delay, // delays[index] = pop()
	native,       // Call a precompiled C++ evaluator in native_operations[index].
	finite,       // APyTypes evaluator. Uses finite_operations[index].
	custom,       // Custom operation. Uses custom_source[index].
	forward_value // Forward the current value on the stack (push(pop()), i.e. do nothing).
};

using result_index_type = std::uint16_t;

struct instruction final {
	constexpr instruction() noexcept // NOLINT(cppcoreguidelines-pro-type-member-init)
		: index(0) {}

	union {
		// Index used by push_input, push_result, push_delay, update_delay, native, finite and custom.
		std::size_t index;
		// Constant value used by push_constant and cmul.
		number value;
	};
	// Index into where the result of the instruction will be stored. If the result should be ignored, this index will be one past the last valid result index.
	result_index_type result_index = 0;
	// Specifies what kind of operation the instruction should execute.
	instruction_type type = instruction_type::forward_value;
};

} // namespace asic

#endif // ASIC_SIMULATION_INSTRUCTION_HPP
