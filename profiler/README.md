# Calibrate execution on your machine

Run the installed package with the same CPU affinity, thread count and device you
will use for simulation. Keep the machine idle. Set OpenMP options before Python
starts, since importing Scaluq initializes Kokkos.

```sh
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false
python -m scaluq.profile --precision f64 --min-nqubits 4 --max-nqubits 20
```

The command replaces the cache file atomically. The default is
`$XDG_CACHE_HOME/scaluq/profile.json` or `~/.cache/scaluq/profile.json` on Unix
and `%LOCALAPPDATA%\scaluq\profile.json` on Windows. Use `--output PATH`
to keep different configurations. For multiple workloads in one profile, pass
`--kind StateVector StateVectorBatched DensityMatrix --batch-size 8` and one or
more compiled precisions after `--precision`. The default is a single StateVector
at the package's default precision. `--max-state-mib 128` limits **each** candidate.
Allow room for up to four resident states, padding, scratch and runtime buffers.
Use `--plot timing.png` with matplotlib installed to plot the medians. Measurement
and runtime selection need only Scaluq and the Python standard library.

## Use a profile

Scaluq reads `SCALUQ_PROFILE` at initialization, or checks the cache when that
variable is unset. A missing cache is normal. If a discovered file cannot be used,
Scaluq prints one diagnostic and keeps the defaults. Profiles must match the
schema, backend, effective Kokkos host thread count and Scaluq build version.

### C++

```cpp
#include <scaluq/all.hpp>
#include <type_traits>

int main() {
    using namespace scaluq;
    initialize();  // Or initialize("profile.json") for a specific file.
    with_auto_state<Precision::F64>(14, [](auto& state) {
        using State = std::remove_cvref_t<decltype(state)>;
        ComplexMatrix x(2, 2);
        x << 0, 1, 1, 0;
        auto x_gate = gate::DenseMatrix<State::prec, State::space>({0}, x);
        x_gate->update_quantum_state(state);
    });
    finalize();
}
```

Use `with_auto_state_batched<Prec>(batch_size, n_qubits, fn)` or
`with_auto_density_matrix<Prec>(n_qubits, fn)` for the other state types.
Each helper constructs a state in the selected space and destroys it when the
callback returns. Return a value with the same type for every space or return
`void`. The callback receives a reference, so strip the reference to access the
state type's compile-time constants.

### Python

```python
import scaluq as sq  # Initializes Scaluq and discovers the profile.

state = sq.StateVector(14, space="auto")
partner = sq.StateVector(14, precision=state.prec, space=state.space)
random_state = sq.StateVector.Haar_random_state(14, seed=7, space="auto")
```

Use `sq.initialize("profile.json")` after import to select a specific profile.
Explicit paths raise `RuntimeError` for unreadable files and `ValueError` for
malformed or incompatible profiles. The corresponding C++ exceptions are
`std::runtime_error` and `std::invalid_argument`. A failed replacement leaves
the previous settings in effect. Apply profiles before starting concurrent work.
Finalization clears the profile and restores the initial threshold.

Automatic placement applies at construction, including batched states, density
matrices and uninitialized states. Omitted spaces and missing rules select
`default`. On CPU builds `host` aliases `default`. Use `precision=state.prec`
and `space=state.space` for matching dense and sparse matrix gates.

## Interpret the results

* The circuit applies RX, RZ and an Ecr to the next qubit around a ring. It times
  resident circuit updates including Python dispatch and the final fence. Creation,
  transfers for initial placement, warmup, pilots and the initial fence are outside
  samples. Use representative ranges and remeasure for different hardware or workloads.
* Warm mode runs repeated circuits per sample. Cold mode scans a separate nonzero
  byte buffer for an absent byte before **each** timed circuit. Set `--scratch-mib`
  above the host last-level cache size, preferably several times larger. This is
  best-effort eviction. Private caches on other cores and GPU caches may stay warm.
  Cold samples sum individual synchronized intervals and include more timing overhead.
* Pilots adapt iterations separately for each size and candidate toward 25 ms.
  The iteration cap is 100,000 and predicted sample wall time including eviction
  is limited to five times the target. A single large circuit may exceed that
  budget. Inspect `niter` and relative IQR for short or noisy measurements.
* Nine samples rotate the starting space each round. Each timing stores ns per
  circuit for each sample, median, inclusive quartiles and relative IQR. Each fit
  chooses one crossover minimizing summed log time with a 5% cost on the challenger.
  This favors staying on the incumbent around ties. The last placement rule extends
  above the measured range. Check device capacity before extrapolating.

Schema version 1 stores `environment`, `thresholds`, optional
`host_parallel_threshold_bytes`, and separate `measurement` and `timings` fields.
For example, a rule list at `thresholds.StateVector.f64` can be
`[{"min_bytes": 0, "space": "host"}, {"min_bytes": 1048576, "space": "default"}]`.
Rules start at zero and increase in both byte count and order
(`host_serial`, `host`, `default`). State size is the number of logical complex
entries times 16, 8, 4 or 4 bytes for F64, F32, F16 or BF16. Batches multiply
the entry count by batch size and density matrices square the vector dimension.

## Host dispatch and kernel coverage

`get_host_parallel_threshold_bytes()` and `set_host_parallel_threshold_bytes(bytes)`
are available in C++ and Python. The initial 64 KiB is a provisional default.
`SCALUQ_HOST_PARALLEL_THRESHOLD` in unsigned decimal bytes overrides profile settings.
A direct setter takes effect immediately. Zero requests OpenMP for every eligible
range. The profiler forces OpenMP and the serial fallback on separate `host` states,
measures `host_serial` as a reference, and restores the old setting. It pools median
fallback-to-OpenMP ratios by footprint across vector workloads. If OpenMP never
wins, the threshold is one byte above the largest measurement. GPU builds compare
the selected CPU path with the device for each kind and precision.

The flat range helper covers packetized 1×1 and fixed 2×2 through 8×8 matrix updates,
swap and permutation on vectors and batches. Each operation counts active bytes
once, including all packets per block and excluding inactive controls. Below the
threshold a direct loop bypasses OpenMP. Above it each worker gets a contiguous
range. Both paths call the same loop body once per range. HostSerial and device
builds retain their native flat policies.

For further migrations, pass the number of independent items and the bytes covered
by each item. The packet operations in #512 already supply both. To integrate the
bounded contiguous runs in #513, specialize the host range body to advance from
its first packet to its end in runs of at most 16 packets. Stop at each skipped-bit
or batch-row boundary and at the worker end. A run of one uses the same packet
operation. Keep the threshold in bytes before grouping so tiling cannot change it.
Keep multidimensional policies with layout-specific traversal, team kernels with
scratch or barriers, scans and reductions on their current policies until equivalent
scheduling and accumulation semantics are tested. Density matrix block kernels
participate in placement only. The legacy analyzer and plotting modules here read
archived benchmark data with an older format.
