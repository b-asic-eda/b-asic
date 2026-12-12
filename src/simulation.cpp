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
			"Algorithm signals use APyTypes arithmetic with data_type, otherwise complex double precision. "
			"Logical integer signals use exact integer arithmetic in both modes.")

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
			"Return independent snapshots of all saved traces, indexed by operation result key.\n"
			"Each array contains samples at the signal's native rate. Ordinary traces are complex128 NumPy arrays.\n"
			"Finite arithmetic uses APyTypes arrays (NumPy bool for predicates); literal traces retain their own format.\n"
			"Logical integer traces are NumPy integer arrays, or object arrays for integers outside int64.")

		.def("clear_results", &simulation::clear_results,
			"Clear all results that were saved until now.")

		.def("clear_state", &simulation::clear_state,
			"Clear all current state of the simulation, except for the results and iteration.");
	// clang-format on
}

} // namespace asic
