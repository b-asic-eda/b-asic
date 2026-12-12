#ifndef ASIC_SIMULATION_TRACE_HPP
#define ASIC_SIMULATION_TRACE_HPP

#include "compile.hpp"

#include <limits>
#include <memory>
#include <nanobind/ndarray.h>
#include <stdexcept>

namespace asic {

// Equal phase sequences share storage. Keys are still exported as independent snapshots.
struct result_trace {
	std::vector<result_index_type> phases;
	std::vector<result_key> keys;
	bool literal = false;
};
using trace_plan = std::vector<result_trace>;

inline std::size_t trace_size(std::size_t periods, std::size_t rate) {
	if (rate && periods > std::numeric_limits<std::size_t>::max() / rate)
		throw std::length_error("Simulation trace size overflow");
	return periods * rate;
}

// Hand NumPy an independently owned, writable buffer. APyTypes' bulk
// constructors also require writable input, even though they copy its data.
template <typename T>
nanobind::object numpy_snapshot(std::vector<T> values, std::size_t count, bool component_pairs = false) {
	auto storage = std::make_unique<std::vector<T>>(std::move(values));
	auto* data = storage->data();
	auto owner = nanobind::capsule(storage.get(), [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
	storage.release();
	std::size_t shape[] = {count, 2};
	return nanobind::ndarray<nanobind::numpy, T>(data, component_pairs ? 2 : 1, shape, owner).cast();
}

} // namespace asic
#endif
