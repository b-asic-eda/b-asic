#include "simulation.hpp"

#include "simulation/simulation.hpp"

#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace asic {

void define_simulation_class(nanobind::module_& module) {
	module.attr("apytypes_cpp_version") = apytypes_cpp_version;
	// clang-format off
	nb::class_<simulation>(module, "FastSimulation", nb::is_weak_referenceable())
		.def(nb::init<nb::handle, nb::object, nb::object>(),
			nb::arg("sfg"), nb::arg("input_providers").none() = nb::none(), nb::arg("data_type").none() = nb::none(),
			"Construct a simulator; data_type selects APyTypes arithmetic, otherwise use complex double precision.")

		.def("set_input", &simulation::set_input,
			nb::arg("index"), nb::arg("input_provider"),
			"Set the input function used to get values for the specific input at the given index to the internal SFG.")

		.def("set_inputs", &simulation::set_inputs,
			nb::arg("input_providers"),
			"Set the input functions used to get values for the inputs to the internal SFG.")

		.def("step", &simulation::step,
			nb::arg("save_results") = true,
			"Run one iteration of the simulation and return the resulting output values.")

		.def("run_until", &simulation::run_until,
			nb::arg("iteration"), nb::arg("save_results") = true,
			"Run the simulation until its iteration is greater than or equal to the given iteration\n"
			"and return the output values of the last iteration.")

		.def("run_for", &simulation::run_for,
			nb::arg("iterations"), nb::arg("save_results") = true,
			"Run a given number of iterations of the simulation and return the output values of the last iteration.")

		.def("run", &simulation::run,
			nb::arg("save_results") = true,
			"Run the simulation until the end of its input arrays and return the output values of the last iteration.")

		.def_prop_ro("iteration", &simulation::iteration,
			"Get the current iteration number of the simulation.")

		.def_prop_ro("input_samples_per_iteration", &simulation::input_samples_per_iteration,
			"Get the number of samples consumed per original input in one period.")

		.def_prop_ro("output_samples_per_iteration", &simulation::output_samples_per_iteration,
			"Get the number of samples produced per original output in one period.")

		.def_prop_ro("results", &simulation::results,
			"Get a mapping from result keys to NumPy or APyTypes arrays containing all results, including intermediate values,\n"
			"calculated for each iteration up until now that was run with save_results enabled.\n"
			"The mapping is indexed using the key() method of Operation with the appropriate output index.\n"
			"Example result after 3 iterations: {\"c1\": [3, 6, 7], \"c2\": [4, 5, 5], \"bfly1.0\": [7, 0, 0], \"bfly1.1\": [-1, 0, 2], \"0\": [7, -2, -1]}")

		.def("clear_results", &simulation::clear_results,
			"Clear all results that were saved until now.")

		.def("clear_state", &simulation::clear_state,
			"Clear all current state of the simulation, except for the results and iteration.");
	// clang-format on
}

} // namespace asic
