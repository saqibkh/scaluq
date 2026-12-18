#pragma once

#include <scaluq/types.hpp>

namespace scaluq::internal {

#ifdef KOKKOS_ENABLE_OPENMP
// Share one loop between the caller and the OpenMP workers. Keep the call boundary
// at a contiguous range, so even a large packet operation has just one inline site.
template <class Op>
[[gnu::noinline]] void host_range(std::uint64_t begin, std::uint64_t end, const Op& op) {
    // A private copy lets GCC hoist invariant captures past stores in the loop.
    const Op local = op;
    for (auto i = begin; i < end; ++i) local(i);
}
#endif

// Only for independent, uniform, zero-based ranges. Count logical state bytes touched
// once, independent of packet width, number of targets and load/store multiplicity.
template <ExecutionSpace Space, std::uint64_t BytesPerItem, class Op>
void parallel_for(const char* label, std::uint64_t count, const Op& op) {
    using Policy = Kokkos::RangePolicy<SpaceType<Space>>;
#ifdef KOKKOS_ENABLE_OPENMP
    if constexpr (Space == ExecutionSpace::Host) {
        if (count * BytesPerItem < get_host_parallel_threshold_bytes()) {
            host_range(0, count, op);
            return;
        }
        const std::uint64_t workers = SpaceType<Space>().concurrency();
        const auto width = count / workers;
        const auto extra = count % workers;
        Kokkos::parallel_for(label, Policy(0, workers).set_chunk_size(1), [=](std::uint64_t w) {
            const auto begin = w * width + Kokkos::min(w, extra);
            host_range(begin, begin + width + (w < extra), op);
        });
    } else
#endif
    {
        Kokkos::parallel_for(label, Policy(0, count), op);
    }
}

}  // namespace scaluq::internal
