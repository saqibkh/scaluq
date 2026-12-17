# Calibrate execution on your machine

Run the installed package with the same CPU affinity, thread count and device you
will use for simulation. Keep the machine idle. Set OpenMP options before Python
starts, since importing Scaluq initializes Kokkos.

```sh
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false
python -m scaluq.profile --precision f64 --min-nqubits 4 --max-nqubits 20
```

The command replaces `~/.cache/scaluq/profile.json` atomically. Use `--output PATH`
to keep different configurations. For multiple workloads in one profile, pass
`--kind StateVector StateVectorBatched DensityMatrix --batch-size 8` and one or
more compiled precisions after `--precision`. The default is a single StateVector
at the package's default precision. `--max-state-mib 128` limits **each** candidate.
Allow room for up to four resident states, padding, scratch and runtime buffers.
Use `--plot timing.png` with matplotlib installed to plot the medians. Measurement
and runtime selection need only Scaluq and the Python standard library.

## Use a profile

```python
import scaluq as sq

state = sq.StateVector(14, space="auto")
partner = sq.StateVector(14, space=sq.space_of(state))
with sq.use_auto_space():
    random_state = sq.StateVector.Haar_random_state(14, seed=7)
    pinned = sq.StateVector(14, space="default")
```

Automatic selection happens once at construction, including for batched states,
density matrices and uninitialized states. Pass `space=sq.space_of(state)` and the
same precision to `sq.gate.DenseMatrix` or `sq.gate.SparseMatrix`. On CPU builds
`host` aliases `default` and `space_of` returns the canonical name `default`.
Explicit spaces always win. The context changes only the default for new states
in the current Python context.

The first automatic request or `sq.load_profile()` reads `SCALUQ_PROFILE` if set,
otherwise the user cache. Call `sq.load_profile(path)` for a specific file or
`sq.set_profile(data)` for a decoded dictionary. Both return whether the profile
was accepted. Missing or malformed discovered files and schema, backend, Kokkos
host thread count or Scaluq version mismatches warn and select `default`.
Explicit file and format errors raise exceptions. Use `sq.set_profile(None)` to
restore the previous threshold and re-enable discovery. Profiles and the host
threshold are process-wide. Load or replace them before starting concurrent work.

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
