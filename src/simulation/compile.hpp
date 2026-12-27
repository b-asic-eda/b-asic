#ifndef ASIC_SIMULATION_COMPILE_HPP
#define ASIC_SIMULATION_COMPILE_HPP

#include "instruction.hpp"
#include "native_operation.hpp"

#define NOMINMAX
#include <cstddef>
#include <nanobind/nanobind.h>
#include <string>
#include <utility>
#include <vector>

namespace asic {

using result_key = std::string;
enum class input_kind { algorithm, boolean, integer };

struct simulation_code final {
	struct finite_operation final {
		nanobind::object operation;
		std::size_t input_count;
		std::size_t output_index;
		operation_type type;
		bool integer_output;
		bool integer_operands;
		bool boolean_output;
	};
	struct custom_operation final {
		// Python function used to evaluate the custom operation.
		nanobind::object evaluate_output{};
		// Number of inputs that the custom operation takes.
		std::size_t input_count = 0;
		// Number of outputs that the custom operation gives.
		std::size_t output_count = 0;
	};

	struct custom_source final {
		// Index into custom_operations where the custom_operation corresponding to this custom_source is located.
		std::size_t custom_operation_index = 0;
		// Output index of the custom_operation that this source gets it value from.
		std::size_t output_index = 0;
	};

	struct delay_info final {
		// Initial value to set at the start of the simulation.
		number initial_value{};
		nanobind::object exact_initial_value{};
		// The result index where the current value should be stored at the start of each iteration.
		result_index_type result_index = 0;
	};

	// Instructions to execute for one full iteration of the simulation.
	std::vector<instruction> instructions{};
	// Built-in operations with parameters captured as native C++ evaluators.
	std::vector<native_operation> native_operations{};
	std::vector<finite_operation> finite_operations{};
	// Custom operations used by the simulation.
	std::vector<custom_operation> custom_operations{};
	// Signal sources that use custom operations.
	std::vector<custom_source> custom_sources{};
	// Info about the delay operations used in the simulation.
	std::vector<delay_info> delays{};
	// Keys for each result produced by the simulation. The index of the key matches the index of the result in the simulation state.
	std::vector<result_key> result_keys{};
	std::vector<bool> integer_results{};
	std::vector<input_kind> input_kinds{};
	bool has_integers = false;
	// Observations reuse an existing result slot without evaluating or quantizing.
	std::vector<std::pair<result_key, result_index_type>> result_aliases{};
	// Number of values expected as input to the simulation.
	std::size_t input_count = 0;
	// Number of values given as output from the simulation. This will be the number of values left on the stack after a full iteration of the simulation has been run.
	std::size_t output_count = 0;
	// Maximum number of values that need to be able to fit on the stack in order to run a full iteration of the simulation.
	std::size_t required_stack_size = 0;
};

[[nodiscard]] simulation_code compile_simulation(nanobind::handle sfg, bool finite = false);

} // namespace asic

#endif // ASIC_SIMULATION_COMPILE_HPP
