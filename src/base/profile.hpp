#pragma once

#include <scaluq/types.hpp>

namespace scaluq::internal {
inline constexpr std::uint64_t default_host_parallel_threshold = 64 * 1024;
void finish_profile();
std::string default_backend();
Json profile_environment();
std::filesystem::path profile_cache_path();
std::uint64_t state_bytes(const std::string& kind,
                          const std::string& precision,
                          std::uint64_t n_qubits,
                          std::uint64_t batch_size);
}  // namespace scaluq::internal
