#pragma once

#include <cstdint>
#include <filesystem>

namespace scaluq {
// Discover SCALUQ_PROFILE or the user cache on first initialization.
void initialize();
// Activate a validated profile, also when Kokkos is already running.
// Initialize before starting concurrent work. Existing states keep their space.
void initialize(const std::filesystem::path& profile_path);
void finalize();
bool is_initialized();
bool is_finalized();
void synchronize();

// Flat Host kernels run serially below this many active state bytes. Zero forces OpenMP.
std::uint64_t get_host_parallel_threshold_bytes();
void set_host_parallel_threshold_bytes(std::uint64_t bytes);
}  // namespace scaluq

#ifdef SCALUQ_USE_NANOBIND
#include "../python/docstring.hpp"
namespace scaluq::internal {
void bind_kokkos_hpp(nb::module_& m) {
    m.def("get_host_parallel_threshold_bytes",
          &get_host_parallel_threshold_bytes,
          "Return the process-wide OpenMP crossover in active state bytes.")
        .def("set_host_parallel_threshold_bytes",
             &set_host_parallel_threshold_bytes,
             nb::arg("bytes"),
             "Run flat host gate kernels serially below this byte count. Zero forces OpenMP.");
    m.def("initialize",
          nb::overload_cast<>(&initialize),
          "Initialize Scaluq and discover a profile. Called automatically on import.")
        .def("initialize",
             nb::overload_cast<const std::filesystem::path&>(&initialize),
             nb::arg("profile_path"),
             "Activate a profile for this session. Invalid profiles raise ValueError.")
        .def(
            "finalize",
            &finalize,
            DocString()
                .desc("Terminate the Kokkos execution environment. Release the resources.")
                .note(
                    "Finalization fails if there exists `StateVector` allocated. You must use "
                    "`StateVector` only inside inner scopes than the usage of `finalize` or delete "
                    "all of existing `StateVector`.")
                .note("This is automatically called when the program exits. If you call this "
                      "manually, "
                      "you cannot use most of scaluq's functions until the program exits.")
                .build_as_google_style()
                .c_str())
        .def("is_initialized",
             &is_initialized,
             "Return true if :func:`~scaluq.initialize()` is already called.")
        .def("is_finalized",
             &is_finalized,
             "Return true if :func:`~scaluq.finalize()` is already called.")
        .def("synchronize",
             &synchronize,
             DocString()
                 .desc("Synchronize the device if the execution space is not host.")
                 .note("This function is required to ensure that all operations on device are "
                       "finished when you measure the elapsed time of some operations on device.")
                 .build_as_google_style()
                 .c_str());
}
}  // namespace scaluq::internal
#endif
