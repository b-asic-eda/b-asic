#ifndef ASIC_SIMULATION_NATIVE_OPERATION_HPP
#define ASIC_SIMULATION_NATIVE_OPERATION_HPP

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "../number.hpp"
#include "../span.hpp"
#include "operation_type.hpp"

#include <functional>
#include <nanobind/nanobind.h>
#include <optional>

namespace asic {

// Parameters are captured at compilation time. Evaluation never calls Python.
struct native_operation final {
	std::function<number(span<number const>)> evaluate;
	std::size_t input_count;
	operation_type type;
};

[[nodiscard]] std::optional<native_operation> compile_native_operation(nanobind::handle op, std::size_t output_index, operation_type type);

} // namespace asic

#endif // ASIC_SIMULATION_NATIVE_OPERATION_HPP
