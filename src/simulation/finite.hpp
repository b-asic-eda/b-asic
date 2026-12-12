#ifndef ASIC_SIMULATION_FINITE_HPP
#define ASIC_SIMULATION_FINITE_HPP

#include "trace.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace asic {

using input_replacements = std::vector<std::pair<std::size_t, nanobind::object>>;

inline constexpr char apytypes_cpp_version[] = "0.5.1";

// Typed stack for finite algorithm arithmetic and graphs with exact integer paths.
// Algorithm-only double graphs use the dedicated complex-double interpreter.
class finite_backend final {
public:
	finite_backend(nanobind::object data_type, std::vector<input_kind> input_kinds);
	~finite_backend();
	void initialize(simulation_code const& code, trace_plan const& traces);
	std::optional<std::size_t> input_length(nanobind::handle provider) const;
	void set_inputs(input_replacements const& replacements);
	void step(simulation_code const& code, std::uint32_t iteration, std::vector<std::size_t> const& input_samples, bool save_results,
			  trace_plan const& traces, std::size_t const& saved, std::size_t capacity);
	nanobind::list outputs(std::vector<std::size_t> const& output_samples) const;
	nanobind::dict results(trace_plan const& traces, std::size_t saved) const;
	void clear_results();
	void clear_state();

private:
	struct implementation;
	std::unique_ptr<implementation> m_impl;
};

} // namespace asic
#endif
