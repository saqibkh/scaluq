import json

import pytest
import scaluq as sq
from scaluq import _profile as policy


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.delenv("SCALUQ_HOST_PARALLEL_THRESHOLD", raising=False)
    sq.set_profile(None)
    previous = sq.get_host_parallel_threshold_bytes()
    yield {
        "schema_version": 1,
        "environment": policy._environment(),
        "host_parallel_threshold_bytes": 73,
        "thresholds": {
            kind: {sq._DEFAULT_PRECISION: [{"min_bytes": 0, "space": "host_serial"}]}
            for kind in policy._KINDS
        },
    }
    sq.set_profile(None)
    sq.set_host_parallel_threshold_bytes(previous)


@pytest.mark.parametrize(
    "factory,shape",
    [
        (sq.StateVector, (2,)),
        (sq.StateVectorBatched, (3, 2)),
        (sq.DensityMatrix, (2,)),
    ],
)
def test_factories(profile, factory, shape):
    assert sq.set_profile(profile)
    assert sq.get_host_parallel_threshold_bytes() == 73
    kwargs = {"set_same_state": False} if len(shape) == 2 else {}
    for state in (
        factory(*shape, space="auto"),
        factory.uninitialized_state(*shape, space="auto"),
        factory.Haar_random_state(*shape, seed=42, space="auto", **kwargs),
    ):
        assert sq.space_of(state) == "host_serial"
        assert type(factory(*shape, space=sq.space_of(state))) is type(state)
    with sq.use_auto_space():
        with sq.use_auto_space():
            assert sq.space_of(factory(*shape)) == "host_serial"
        assert sq.space_of(factory(*shape, space="default")) == "default"
        assert sq.space_of(factory(*shape)) == "host_serial"
    assert sq.space_of(factory(*shape)) == "default"


def test_context_exit_restores_default(profile):
    sq.set_profile(profile)
    with pytest.raises(RuntimeError):
        with sq.use_auto_space():
            raise RuntimeError("cancelled")
    assert sq.space_of(sq.StateVector(2)) == "default"


def test_bad_replacement_keeps_current_profile(profile):
    sq.set_profile(profile)
    with pytest.raises(ValueError):
        sq.set_profile(dict(profile, thresholds={"unknown": {}}))
    assert sq.get_host_parallel_threshold_bytes() == 73
    assert sq.space_of(sq.StateVector(2, space="auto")) == "host_serial"


def test_byte_boundary(profile):
    prec = sq._DEFAULT_PRECISION
    size = policy._COMPLEX_BYTES[prec] * 16
    for steps in profile["thresholds"].values():
        steps[prec].append({"min_bytes": size, "space": "default"})
    sq.set_profile(profile)
    profile["thresholds"].clear()
    with sq.use_auto_space():
        assert sq.space_of(sq.StateVector(3)) == "host_serial"
        assert sq.space_of(sq.StateVector(4)) == "default"
        assert sq.space_of(sq.DensityMatrix(2)) == "default"
        assert sq.space_of(sq.StateVectorBatched(3, 2)) == "host_serial"
        assert sq.space_of(sq.StateVectorBatched(4, 2)) == "default"
    with pytest.raises(TypeError):
        sq.space_of(object())


@pytest.mark.parametrize(
    "key", ["schema_version", "default_backend", "omp_threads", "scaluq_version"]
)
def test_mismatch_restores_threshold(profile, key):
    previous = sq.get_host_parallel_threshold_bytes()
    sq.set_profile(profile)
    if key == "schema_version":
        profile[key] = 99
    else:
        profile["environment"][key] = "other"
    with pytest.warns(RuntimeWarning, match=key):
        assert not sq.set_profile(profile)
    assert sq.space_of(sq.StateVector(1, space="auto")) == "default"
    assert sq.get_host_parallel_threshold_bytes() == previous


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
def test_invalid_rules(profile, steps):
    profile["thresholds"]["StateVector"]["f64"] = steps
    with pytest.raises(ValueError):
        sq.set_profile(profile)


@pytest.mark.parametrize("value", [-1, 1.5, 2**64, False, None])
def test_invalid_bytes(profile, value):
    profile["host_parallel_threshold_bytes"] = value
    with pytest.raises(ValueError):
        sq.set_profile(profile)


def test_discovery(profile, tmp_path, monkeypatch):
    cache = tmp_path / "profile.json"
    override = tmp_path / "other.json"
    monkeypatch.setattr(policy, "_cache_path", lambda: cache)
    monkeypatch.delenv("SCALUQ_PROFILE", raising=False)
    with pytest.warns(RuntimeWarning, match="Cannot load"):
        assert sq.space_of(sq.StateVector(1, space="auto")) == "default"
    cache.write_text(json.dumps(profile))
    assert sq.load_profile()
    assert sq.get_host_parallel_threshold_bytes() == 73
    override.write_text(json.dumps(dict(profile, host_parallel_threshold_bytes=99)))
    monkeypatch.setenv("SCALUQ_PROFILE", str(override))
    sq.set_profile(None)
    assert sq.space_of(sq.StateVector(1, space="auto")) == "host_serial"
    assert sq.get_host_parallel_threshold_bytes() == 99
    assert sq.load_profile(cache)
    assert sq.get_host_parallel_threshold_bytes() == 73
    override.write_text("{")
    with pytest.raises(ValueError):
        sq.load_profile(override)
    with pytest.warns(RuntimeWarning, match="Cannot load"):
        assert not sq.load_profile()


def test_space_specific_gate(profile):
    import numpy as np

    sq.set_profile(profile)
    state = sq.StateVector(3, space="auto")
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    gate = sq.gate.DenseMatrix([1], matrix, space=sq.space_of(state))
    gate.update_quantum_state(state)
    assert state.get_amplitude_at(2) == 1


@pytest.mark.parametrize("threshold", [0, 2**64 - 1])
def test_host_controlled_gate(profile, threshold):
    sq.set_host_parallel_threshold_bytes(threshold)
    state = sq.StateVector(5, space="host")
    sq.gate.X(1).update_quantum_state(state)
    sq.gate.CX(1, 4).update_quantum_state(state)
    assert state.get_amplitude_at(18) == 1
    assert sq.space_of(state) == (
        "default" if sq.get_default_execution_space() == "host" else "host"
    )


def test_threshold_env_override(profile, monkeypatch):
    previous = sq.get_host_parallel_threshold_bytes()
    monkeypatch.setenv("SCALUQ_HOST_PARALLEL_THRESHOLD", str(previous))
    sq.set_profile(profile)
    assert sq.get_host_parallel_threshold_bytes() == previous
