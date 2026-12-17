#include <Kokkos_Core.hpp>
#include <atomic>
#include <scaluq/kokkos.hpp>

#include "profile.hpp"

namespace scaluq {
namespace {
std::atomic<std::uint64_t> host_parallel_threshold{internal::default_host_parallel_threshold};
}

std::uint64_t get_host_parallel_threshold_bytes() {
    return host_parallel_threshold.load(std::memory_order_relaxed);
}

void set_host_parallel_threshold_bytes(std::uint64_t bytes) {
    host_parallel_threshold.store(bytes, std::memory_order_relaxed);
}

void finalize() {
    internal::finish_profile();
    set_host_parallel_threshold_bytes(internal::default_host_parallel_threshold);
    Kokkos::finalize();
}
bool is_initialized() { return Kokkos::is_initialized(); }
bool is_finalized() { return Kokkos::is_finalized(); }
void synchronize() { Kokkos::fence(); }
}  // namespace scaluq
