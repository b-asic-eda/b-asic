#ifndef ASIC_SIMULATION_NATIVE_OPERATION_HPP
#define ASIC_SIMULATION_NATIVE_OPERATION_HPP

#include "../number.hpp"
#include "../span.hpp"

#include <functional>
#include <optional>
#include <pybind11/pybind11.h>
#include <string>

namespace asic {

// Parameters are captured at compilation time. Evaluation never calls Python.
struct native_operation final {
	std::function<number(span<number const>)> evaluate;
	std::size_t input_count;
	std::string name;
};

[[nodiscard]] std::optional<native_operation> compile_native_operation(pybind11::handle op, std::size_t output_index);

} // namespace asic

#endif // ASIC_SIMULATION_NATIVE_OPERATION_HPP
