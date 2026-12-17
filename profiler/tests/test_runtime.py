import json
import subprocess
import sys

import pytest
import scaluq as sq
from scaluq import profile as policy


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.delenv("SCALUQ_HOST_PARALLEL_THRESHOLD", raising=False)
    previous = sq.get_host_parallel_threshold_bytes()
    env = policy._profile_environment()
    data = {
        "schema_version": 1,
        "environment": env,
        "host_parallel_threshold_bytes": 73,
        "thresholds": {
            kind: {sq._DEFAULT_PRECISION: [{"min_bytes": 0, "space": "host_serial"}]}
            for kind in policy._KINDS
        },
    }
    yield data
    monkeypatch.delenv("SCALUQ_HOST_PARALLEL_THRESHOLD", raising=False)
    activate(
        tmp_path,
        dict(
            data,
            thresholds={},
            environment=policy._profile_environment(),
            schema_version=1,
            host_parallel_threshold_bytes=previous,
        ),
    )


def activate(tmp_path, profile):
    path = tmp_path / "explicit.json"
    path.write_text(json.dumps(profile))
    sq.initialize(path)


@pytest.mark.parametrize(
    "factory,shape",
    [
        (sq.StateVector, (2,)),
        (sq.StateVectorBatched, (3, 2)),
        (sq.DensityMatrix, (2,)),
    ],
)
def test_factories(tmp_path, profile, factory, shape):
    activate(tmp_path, profile)
    assert sq.get_host_parallel_threshold_bytes() == 73
    kwargs = {"set_same_state": False} if len(shape) == 2 else {}
    for state in (
        factory(*shape, space="auto"),
        factory.uninitialized_state(*shape, space="auto"),
        factory.Haar_random_state(*shape, seed=42, space="auto", **kwargs),
    ):
        assert state.space == "host_serial"
        assert state.prec == sq._DEFAULT_PRECISION
        assert type(factory(*shape, precision=state.prec, space=state.space)) is type(state)
        with pytest.raises(AttributeError):
            state.space = "default"
        with pytest.raises(AttributeError):
            state.prec = "f32"
    assert factory(*shape).space == "default"


def test_bad_replacement_keeps_current_profile(tmp_path, profile):
    activate(tmp_path, profile)
    with pytest.raises(RuntimeError):
        sq.initialize(tmp_path / "missing.json")
    with pytest.raises(ValueError):
        activate(tmp_path, dict(profile, thresholds={"unknown": {}}))
    assert sq.get_host_parallel_threshold_bytes() == 73
    assert sq.StateVector(2, space="auto").space == "host_serial"


def test_byte_boundary(tmp_path, profile):
    prec = sq._DEFAULT_PRECISION
    size = {"f64": 16, "f32": 8, "f16": 4, "bf16": 4}[prec] * 16
    for steps in profile["thresholds"].values():
        steps[prec].append({"min_bytes": size, "space": "default"})
    activate(tmp_path, profile)
    assert sq.StateVector(3, space="auto").space == "host_serial"
    assert sq.StateVector(4, space="auto").space == "default"
    assert sq.DensityMatrix(2, space="auto").space == "default"
    assert sq.StateVectorBatched(3, 2, space="auto").space == "host_serial"
    assert sq.StateVectorBatched(4, 2, space="auto").space == "default"


@pytest.mark.parametrize(
    "key", ["schema_version", "default_backend", "omp_threads", "scaluq_version"]
)
def test_mismatch(tmp_path, profile, key):
    if key == "schema_version":
        profile[key] = 99
    else:
        profile["environment"][key] = "other"
    with pytest.raises(ValueError, match=key):
        activate(tmp_path, profile)


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [{}],
        [{"min_bytes": True, "space": "host"}],
        [{"min_bytes": 1, "space": "host"}],
        [{"min_bytes": 0, "space": "cuda"}],
        [{"min_bytes": 0, "space": "host"}, {"min_bytes": 4, "space": "host_serial"}],
        [{"min_bytes": 0, "space": "host"}, {"min_bytes": 0, "space": "default"}],
    ],
)
def test_invalid_rules(tmp_path, profile, steps):
    profile["thresholds"]["StateVector"]["f64"] = steps
    with pytest.raises(ValueError):
        activate(tmp_path, profile)


@pytest.mark.parametrize("value", [-1, 1.5, 2**64, False, None])
def test_invalid_bytes(tmp_path, profile, value):
    profile["host_parallel_threshold_bytes"] = value
    with pytest.raises(ValueError):
        activate(tmp_path, profile)


def test_discovery(profile, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("SCALUQ_PROFILE", raising=False)
    cache = tmp_path / "scaluq" / "profile.json"
    cache.parent.mkdir()
    override = tmp_path / "other.json"

    def start():
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import scaluq as s; s.initialize(); "
                "print(s.get_host_parallel_threshold_bytes(), s.StateVector(1, space='auto').space)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip(), result.stderr.count("ignoring profile")

    assert start() == ("65536 default", 0)
    cache.write_text(json.dumps(profile))
    assert start() == ("73 host_serial", 0)
    cache.write_text(json.dumps(dict(profile, schema_version=2)))
    assert start() == ("65536 default", 1)
    override.write_text(json.dumps(dict(profile, host_parallel_threshold_bytes=99)))
    monkeypatch.setenv("SCALUQ_PROFILE", str(override))
    assert start() == ("99 host_serial", 0)
    override.write_text("{")
    assert start() == ("65536 default", 1)
    with pytest.raises(ValueError):
        sq.initialize(str(override))
    monkeypatch.setenv("NB_STUBGEN", "1")
    result = subprocess.run(
        [sys.executable, "-c", "import scaluq as s; assert not s.is_initialized()"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ignoring profile" not in result.stderr


def test_space_specific_gate(tmp_path, profile):
    import numpy as np

    activate(tmp_path, profile)
    state = sq.StateVector(3, space="auto")
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    gate = sq.gate.DenseMatrix([1], matrix, precision=state.prec, space=state.space)
    gate.update_quantum_state(state)
    assert state.get_amplitude_at(2) == 1


@pytest.mark.parametrize("threshold", [0, 2**64 - 1])
def test_host_controlled_gate(profile, threshold):
    sq.set_host_parallel_threshold_bytes(threshold)
    state = sq.StateVector(5, space="host")
    sq.gate.X(1).update_quantum_state(state)
    sq.gate.CX(1, 4).update_quantum_state(state)
    assert state.get_amplitude_at(18) == 1
    assert state.space == ("default" if sq.get_default_execution_space() == "host" else "host")


def test_threshold_env_override(tmp_path, profile, monkeypatch):
    monkeypatch.setenv("SCALUQ_HOST_PARALLEL_THRESHOLD", "42")
    activate(tmp_path, profile)
    assert sq.get_host_parallel_threshold_bytes() == 42
