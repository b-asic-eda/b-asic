#ifndef ASIC_SIMULATION_FINITE_HPP
#define ASIC_SIMULATION_FINITE_HPP

#include "compile.hpp"

#include <cstdint>
#include <memory>
#include <optional>

namespace asic {

inline constexpr char apytypes_cpp_version[] = "0.5.1";

using result_phase_map = std::vector<std::pair<result_key, std::vector<result_index_type>>>;

// APyTypes objects stay in C++ between iterations. Python is used only at the
// input/result boundaries and for operations without a scalar C++ equivalent.
class finite_backend final {
public:
	finite_backend(nanobind::object data_type, std::size_t input_count);
	~finite_backend();
	void initialize(simulation_code const& code);
	std::optional<std::size_t> input_length(nanobind::handle provider) const;
	void set_input(std::size_t index, nanobind::handle provider);
	void step(simulation_code const& code, std::uint32_t iteration, std::vector<std::size_t> const& input_samples, bool save_results);
	nanobind::list outputs(std::vector<std::size_t> const& output_samples) const;
	nanobind::dict results(simulation_code const& code, result_phase_map const& phases) const;
	void clear_results();
	void clear_state();

private:
	struct implementation;
	std::unique_ptr<implementation> m_impl;
};

} // namespace asic
#endif
