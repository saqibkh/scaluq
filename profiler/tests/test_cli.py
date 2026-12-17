import json
from unittest.mock import Mock

import pytest
import scaluq as sq
from scaluq import profile


def test_monotonic_fit():
    # One noisy win at 16, then a sustained crossover at 64.
    points = [(8, 5, 10), (16, 11, 10), (32, 6, 10), (64, 15, 10), (128, 22, 10)]
    assert profile._crossover(points) == 64
    assert profile._crossover([(8, 10.4, 10)]) > 8
    assert profile._crossover([(8, 11, 10)]) == 0


def test_two_crossovers():
    rows = [
        dict(
            kind="StateVector",
            precision="f64",
            bytes=size,
            times={
                "host": {"median_ns": 10},
                "host_fallback": {"median_ns": serial},
                "default": {"median_ns": device},
            },
        )
        for size, serial, device in [(16, 3, 7), (32, 14, 13), (64, 20, 5)]
    ]
    fit = profile._fit(rows)
    assert fit["host_parallel_threshold_bytes"] == 32
    assert fit["thresholds"]["StateVector"]["f64"] == [
        {"min_bytes": 0, "space": "host"},
        {"min_bytes": 64, "space": "default"},
    ]


def test_calibration(monkeypatch):
    monkeypatch.setattr(profile, "perf_counter_ns", lambda: 0)
    assert profile._calibrate(lambda n: n * 100, 1000) == 11
    assert profile._calibrate(lambda n: n * 1100, 1000) == 1
    assert profile._calibrate(lambda n: n, 1000, max_iters=20) == 20
    monkeypatch.setattr(profile, "perf_counter_ns", iter([0, 10000]).__next__)
    assert profile._calibrate(lambda n: n, 1000) == 1


@pytest.mark.parametrize("cold", [True, False])
def test_timing_boundaries(monkeypatch, cold):
    events = []
    monkeypatch.setattr(sq, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(profile, "perf_counter_ns", lambda: events.append("clock") or len(events))
    scratch = Mock()
    scratch.find.side_effect = lambda value: events.append("evict")
    elapsed = profile._sample(lambda: events.append("run"), 2, scratch if cold else None)
    if cold:
        assert events == ["sync"] + ["evict", "clock", "run", "sync", "clock"] * 2
        assert elapsed == 6
    else:
        assert events == ["sync", "clock", "run", "run", "sync", "clock"]
        assert elapsed == 4


def test_interleaving_and_restore(monkeypatch):
    previous = sq.get_host_parallel_threshold_bytes()
    events = []
    monkeypatch.setattr(profile, "_calibrate", lambda measure, target: 3)
    monkeypatch.setattr(profile, "_sample", lambda name, n, scratch: events.append(name) or n)
    stats = profile._measure({"host": "a", "host_fallback": "b"}, 3, 1000, None)
    assert events == list("ab" "ab" "ba" "ab")
    assert stats["host"]["niter"] == 3
    assert stats["host"]["median_ns"] == 1
    assert stats["host"]["relative_iqr"] == 0
    assert sq.get_host_parallel_threshold_bytes() == previous


@pytest.mark.parametrize("mode", ["warm", "cold"])
def test_run_benchmark(tmp_path, mode, monkeypatch):
    monkeypatch.delenv("SCALUQ_HOST_PARALLEL_THRESHOLD", raising=False)
    path = tmp_path / "profile.json"
    profile.main(
        [
            "--cache-mode",
            mode,
            "--scratch-mib",
            "1",
            "--kind",
            "StateVector",
            "StateVectorBatched",
            "DensityMatrix",
            "--min-nqubits",
            "2",
            "--max-nqubits",
            "2",
            "--samples",
            "7",
            "--target-ms",
            "1",
            "--output",
            str(path),
        ]
    )
    result = json.loads(path.read_text())
    assert result["schema_version"] == 1
    assert len(result["timings"]) == 3
    assert len(result["timings"][0]["times"]["host_serial"]["samples_ns"]) == 7
    assert result["measurement"]["cache_mode"] == mode
    previous = sq.get_host_parallel_threshold_bytes()
    try:
        sq.initialize(str(path))
        assert sq.get_host_parallel_threshold_bytes() == result["host_parallel_threshold_bytes"]
    finally:
        path.write_text(
            json.dumps(dict(result, thresholds={}, host_parallel_threshold_bytes=previous))
        )
        sq.initialize(path)
