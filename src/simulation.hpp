#ifndef ASIC_SIMULATION_HPP
#define ASIC_SIMULATION_HPP

#define NOMINMAX
#include <nanobind/nanobind.h>

namespace asic {

void define_simulation_class(nanobind::module_& module);

} // namespace asic

#endif // ASIC_SIMULATION_HPP
