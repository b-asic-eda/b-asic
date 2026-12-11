#ifndef ASIC_SIMULATION_NATIVE_OPERATION_HPP
#define ASIC_SIMULATION_NATIVE_OPERATION_HPP

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "../number.hpp"
#include "../span.hpp"

#include <functional>
#include <nanobind/nanobind.h>
#include <optional>
#include <string>

namespace asic {

// Parameters are captured at compilation time. Evaluation never calls Python.
struct native_operation final {
	std::function<number(span<number const>)> evaluate;
	std::size_t input_count;
	std::string name;
};

[[nodiscard]] std::optional<native_operation> compile_native_operation(nanobind::handle op, std::size_t output_index);

} // namespace asic

#endif // ASIC_SIMULATION_NATIVE_OPERATION_HPP
