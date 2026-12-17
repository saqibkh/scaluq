#pragma once

#include <utility>

#include "state/density_matrix.hpp"
#include "state/state_vector.hpp"
#include "state/state_vector_batched.hpp"

namespace scaluq {
namespace internal {
ExecutionSpace recommend_execution_space(const std::string& kind,
                                         const std::string& precision,
                                         std::uint64_t n_qubits,
                                         std::uint64_t batch_size = 1);

template <template <Precision, ExecutionSpace> class State, Precision Prec, class Fn>
decltype(auto) with_state(ExecutionSpace space, Fn&& fn, auto... dimensions) {
    auto run = [&](auto&& state) -> decltype(auto) { return std::forward<Fn>(fn)(state); };
    if (space == ExecutionSpace::HostSerial)
        return run(State<Prec, ExecutionSpace::HostSerial>(dimensions...));
#ifdef SCALUQ_USE_DEVICE
    if (space == ExecutionSpace::Host) return run(State<Prec, ExecutionSpace::Host>(dimensions...));
#endif
    return run(State<Prec, ExecutionSpace::Default>(dimensions...));
}
}  // namespace internal

// The callback borrows the state for the duration of the call. Its return type
// must be the same for every compiled space and must not reference the state.
template <Precision Prec, class Fn>
decltype(auto) with_auto_state(std::uint64_t n_qubits, Fn&& fn) {
    auto space =
        internal::recommend_execution_space("StateVector", internal::to_string(Prec), n_qubits);
    return internal::with_state<StateVector, Prec>(space, std::forward<Fn>(fn), n_qubits);
}

template <Precision Prec, class Fn>
decltype(auto) with_auto_state_batched(std::uint64_t batch_size, std::uint64_t n_qubits, Fn&& fn) {
    auto space = internal::recommend_execution_space(
        "StateVectorBatched", internal::to_string(Prec), n_qubits, batch_size);
    return internal::with_state<StateVectorBatched, Prec>(
        space, std::forward<Fn>(fn), batch_size, n_qubits);
}

template <Precision Prec, class Fn>
decltype(auto) with_auto_density_matrix(std::uint64_t n_qubits, Fn&& fn) {
    auto space =
        internal::recommend_execution_space("DensityMatrix", internal::to_string(Prec), n_qubits);
    return internal::with_state<DensityMatrix, Prec>(space, std::forward<Fn>(fn), n_qubits);
}
}  // namespace scaluq
