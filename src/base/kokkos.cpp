#include <Kokkos_Core.hpp>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <scaluq/kokkos.hpp>
#include <stdexcept>
#include <string_view>

namespace scaluq {
namespace {
std::atomic<std::uint64_t> host_parallel_threshold{64 * 1024};
}

std::uint64_t get_host_parallel_threshold_bytes() {
    return host_parallel_threshold.load(std::memory_order_relaxed);
}

void set_host_parallel_threshold_bytes(std::uint64_t bytes) {
    host_parallel_threshold.store(bytes, std::memory_order_relaxed);
}

void initialize() {
    if (const char* value = std::getenv("SCALUQ_HOST_PARALLEL_THRESHOLD")) {
        const auto end = value + std::string_view(value).size();
        std::uint64_t bytes;
        const auto [ptr, ec] = std::from_chars(value, end, bytes);
        if (ec != std::errc{} || ptr != end) {
            throw std::invalid_argument("SCALUQ_HOST_PARALLEL_THRESHOLD expects unsigned bytes");
        }
        set_host_parallel_threshold_bytes(bytes);
    }
    Kokkos::initialize();
}
void finalize() { Kokkos::finalize(); }
bool is_initialized() { return Kokkos::is_initialized(); }
bool is_finalized() { return Kokkos::is_finalized(); }
void synchronize() { Kokkos::fence(); }
}  // namespace scaluq
