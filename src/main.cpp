#include "simulation.hpp"

#define NOMINMAX
#include <nanobind/nanobind.h>

NB_MODULE(_b_asic, module) { // NOLINT
	module.doc() = "Better ASIC Toolbox Extension Module.";
	asic::define_simulation_class(module);
}
