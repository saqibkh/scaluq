"""Calibrate state placement and OpenMP dispatch with python -m scaluq.profile."""

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import scaluq as sq

from .scaluq_core import _profile_cache_path, _profile_environment, _state_bytes

_KINDS = ("StateVector", "StateVectorBatched", "DensityMatrix")


def _crossover(points):
    """Fit one split to (bytes, incumbent ns, challenger ns), charging 5% for switching."""
    # Minimize total log runtime (equal relative weights). Moving the split past a
    # point replaces the challenger's cost with the incumbent's. Prefer later ties.
    points = sorted(points)
    cost = best = 0.0
    split = 0
    for i, (_, incumbent, challenger) in enumerate(points):
        cost += math.log(incumbent / (1.05 * challenger))
        if cost <= best:
            best, split = cost, i + 1
    if split == 0:
        return 0
    if split == len(points):
        return points[-1][0] + 1
    return points[split][0]


def _stats(samples, niter):
    median = statistics.median(samples)
    q1, _, q3 = statistics.quantiles(samples, method="inclusive")
    return dict(
        niter=niter,
        samples_ns=samples,
        median_ns=median,
        q1_ns=q1,
        q3_ns=q3,
        relative_iqr=(q3 - q1) / median,
    )


def _sample(run, niter, scratch):
    sq.synchronize()
    if scratch is None:
        start = perf_counter_ns()
        for _ in range(niter):
            run()
        sq.synchronize()
        return perf_counter_ns() - start

    # Read every cache line outside each timed circuit. An inner warm loop here
    # would dilute cold starts. This targets the CPU LLC only.
    total = 0
    for _ in range(niter):
        scratch.find(b"\x00")
        start = perf_counter_ns()
        run()
        sq.synchronize()
        total += perf_counter_ns() - start
    return total


def _calibrate(measure, target_ns, max_iters=100_000):
    niter = 1
    while True:
        start = perf_counter_ns()
        elapsed = max(1, measure(niter))
        wall = max(1, perf_counter_ns() - start)
        # Limit predicted wall time including cache eviction. One circuit is
        # always the minimum even when it alone exceeds the budget.
        cap = min(max_iters, 5 * target_ns * niter // wall)
        if elapsed >= target_ns or niter >= cap:
            return niter
        niter = min(cap, niter * 16, math.ceil(niter * target_ns * 1.1 / elapsed))


def _measure(candidates, samples, target_ns, scratch):
    def measure(name, count):
        # Override outside the timed region, including during warmup and pilots.
        sq.set_host_parallel_threshold_bytes(2**64 - 1 if name == "host_fallback" else 0)
        return _sample(candidates[name], count, scratch)

    previous = sq.get_host_parallel_threshold_bytes()
    try:
        names = list(candidates)
        for name in names:
            measure(name, 1)
        counts = {name: _calibrate(lambda n: measure(name, n), target_ns) for name in names}
        results = {name: [] for name in names}
        for i in range(samples):
            offset = i % len(names)
            for name in names[offset:] + names[:offset]:
                elapsed = measure(name, counts[name])
                results[name].append(elapsed / counts[name])
        return {name: _stats(values, counts[name]) for name, values in results.items()}
    finally:
        sq.set_host_parallel_threshold_bytes(previous)


def _benchmark(kind, precision, n, args, scratch):
    circuit = sq.Circuit(precision=precision)
    for i in range(n):
        circuit.add_gate(sq.gate.RX(i, 0.37, precision=precision))
        circuit.add_gate(sq.gate.RZ(i, 0.21, precision=precision))
        circuit.add_gate(sq.gate.Ecr(i, (i + 1) % n, precision=precision))

    def candidate(space):
        shape = (args.batch_size, n) if kind == "StateVectorBatched" else (n,)
        state = getattr(sq, kind)(*shape, precision=precision, space=space)
        params = {}
        return lambda: circuit.update_quantum_state(state, params, 0)

    candidates = {"host": candidate("host"), "host_serial": candidate("host_serial")}
    if kind != "DensityMatrix":
        candidates["host_fallback"] = candidate("host")
    if sq.get_default_execution_space() != "host":
        candidates["default"] = candidate("default")
    return _measure(candidates, args.samples, args.target_ms * 1_000_000, scratch)


def _fit(timings):
    # Multiple precisions or batches can have the same footprint. Pool ratios
    # before fitting so the split cannot fall between equal byte counts.
    ratios = {}
    for row in timings:
        times = row["times"]
        if "host_fallback" in times:
            ratio = times["host_fallback"]["median_ns"] / times["host"]["median_ns"]
            ratios.setdefault(row["bytes"], []).append(ratio)
    host = _crossover([(size, statistics.median(rs), 1) for size, rs in ratios.items()])
    groups = {}
    for row in timings:
        points = groups.setdefault((row["kind"], row["precision"]), [])
        times = row["times"]
        if "default" in times:
            size = row["bytes"]
            cpu = "host_fallback" if "host_fallback" in times and size < host else "host"
            points.append((size, times[cpu]["median_ns"], times["default"]["median_ns"]))
    rules = {}
    for (kind, precision), points in groups.items():
        steps = [{"min_bytes": 0, "space": "host"}]
        if points:
            split = _crossover(points)
            if split == 0:
                steps[0]["space"] = "default"
            elif split <= max(size for size, *_ in points):
                steps.append({"min_bytes": split, "space": "default"})
        rules.setdefault(kind, {})[precision] = steps
    result = {"thresholds": rules}
    if ratios:
        result["host_parallel_threshold_bytes"] = host
    return result


def _plot(timings, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    series = {}
    for row in timings:
        for space, stats in row["times"].items():
            key = f"{row['kind']} {row['precision']} {space}"
            series.setdefault(key, []).append((row["n_qubits"], stats["median_ns"]))
    for label, points in series.items():
        ax.semilogy(*zip(*points), marker=".", label=label)
    ax.set(xlabel="Qubits", ylabel="Median ns per circuit")
    ax.legend()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--precision",
        nargs="+",
        choices=sq.get_available_precisions(),
        default=[sq._DEFAULT_PRECISION],
    )
    parser.add_argument("--kind", nargs="+", choices=_KINDS, default=["StateVector"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-nqubits", type=int, default=4)
    parser.add_argument("--max-nqubits", type=int, default=20)
    parser.add_argument(
        "--max-state-mib",
        type=int,
        default=128,
        help="Skip larger logical states (limit per candidate)",
    )
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument(
        "--scratch-mib",
        type=int,
        default=128,
        help="Cold CPU cache eviction buffer, choose larger than LLC",
    )
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--target-ms", type=int, default=25)
    parser.add_argument("--output", type=Path, default=_profile_cache_path())
    parser.add_argument("--plot", type=Path, help="Optional plot filename (requires matplotlib)")
    args = parser.parse_args(argv)
    if args.output == Path():
        parser.error("No cache directory available, specify --output PATH")
    if not 2 <= args.min_nqubits <= args.max_nqubits < 64:
        parser.error("Require 2 <= min-nqubits <= max-nqubits < 64")
    if args.samples < 7 or args.samples % 2 == 0:
        parser.error("Choose an odd number of samples >= 7")
    if min(args.target_ms, args.max_state_mib, args.scratch_mib, args.batch_size) < 1:
        parser.error("Durations, sizes and memory limits must be positive")

    scratch = bytearray(b"\x01") * (args.scratch_mib << 20) if args.cache_mode == "cold" else None
    timings = []
    for kind in dict.fromkeys(args.kind):
        batch = args.batch_size if kind == "StateVectorBatched" else 1
        for precision in dict.fromkeys(args.precision):
            for n in range(args.min_nqubits, args.max_nqubits + 1):
                try:
                    size = _state_bytes(kind, precision, n, batch)
                except OverflowError:
                    break
                if size > args.max_state_mib << 20:
                    print(f"Skipping {kind} {precision} from {n} qubits (state size limit)")
                    break
                print(f"Measuring {kind} {precision} at {n} qubits", flush=True)
                times = _benchmark(kind, precision, n, args, scratch)
                timings.append(
                    dict(kind=kind, precision=precision, n_qubits=n, bytes=size, times=times)
                )
    if not timings:
        parser.error("No states fit the size limit")
    settings = {k: v for k, v in vars(args).items() if k not in ("output", "plot")}
    settings["circuit"] = "RX(0.37), RZ(0.21), Ecr to next qubit in ring"
    profile = dict(
        schema_version=1,
        environment=_profile_environment(),
        **_fit(timings),
        measurement=settings,
        timings=timings,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", dir=args.output.parent, delete=False, encoding="utf-8", newline="\n"
    ) as out:
        json.dump(profile, out, indent=2)
        out.write("\n")
    os.replace(out.name, args.output)
    print(f"Saved {args.output}")
    if args.plot:
        _plot(timings, args.plot)


if __name__ == "__main__":
    main()
