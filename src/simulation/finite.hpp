#ifndef ASIC_SIMULATION_FINITE_HPP
#define ASIC_SIMULATION_FINITE_HPP

#include "trace.hpp"

#include <cstdint>
#include <memory>
#include <optional>

namespace asic {

inline constexpr char apytypes_cpp_version[] = "0.5.1";

// APyTypes objects stay in C++ between iterations. Python is used only at the
// input/result boundaries and for operations without a scalar C++ equivalent.
class finite_backend final {
public:
	finite_backend(nanobind::object data_type, std::size_t input_count);
	~finite_backend();
	void initialize(simulation_code const& code, trace_plan const& traces);
	std::optional<std::size_t> input_length(nanobind::handle provider) const;
	void set_input(std::size_t index, nanobind::handle provider);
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
