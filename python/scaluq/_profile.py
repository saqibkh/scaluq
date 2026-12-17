"""Runtime policy shared by state factories and the calibration command."""

import json
import os
import platform
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import metadata
from operator import index
from pathlib import Path

from . import scaluq_core as core

_COMPLEX_BYTES = {"f64": 16, "f32": 8, "f16": 4, "bf16": 4}
_KINDS = ("StateVector", "StateVectorBatched", "DensityMatrix")
_SPACES = ("host_serial", "host", "default")
_auto = ContextVar("scaluq_auto_space", default=False)
_rules = None
_previous_threshold = None


def _cpu_model():
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as info:
            for line in info:
                key, _, value = line.partition(":")
                if key.strip() == "model name":
                    return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _environment():
    try:
        version = metadata.version("scaluq")
    except metadata.PackageNotFoundError:
        version = "uninstalled"
    return {
        "default_backend": core.get_default_execution_space(),
        "omp_threads": core._host_concurrency(),
        "scaluq_version": version,
        "cpu": _cpu_model(),
        **{
            name: os.getenv(name)
            for name in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_DYNAMIC")
        },
    }


def _cache_path():
    return Path.home() / ".cache" / "scaluq" / "profile.json"


def _state_bytes(kind, precision, n_qubits, batch_size=1):
    n = index(n_qubits)
    if not 0 <= n < 64:
        raise ValueError("n_qubits must be in [0, 64)")
    if kind == "DensityMatrix":
        n *= 2
    batch = index(batch_size)
    if batch < 0:
        raise ValueError("batch_size must be nonnegative")
    return (_COMPLEX_BYTES[precision] * batch) << n


def _unsigned(value):
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("Expected an unsigned 64-bit byte count")
    return value


def _validate_rules(thresholds):
    if not isinstance(thresholds, dict):
        raise ValueError("Expected thresholds by state kind")
    rules = {}
    for kind, precisions in thresholds.items():
        if kind not in _KINDS or not isinstance(precisions, dict):
            raise ValueError(f"Invalid thresholds for {kind}")
        for precision, steps in precisions.items():
            if precision not in _COMPLEX_BYTES or not isinstance(steps, list) or not steps:
                raise ValueError(f"Invalid thresholds for {kind}/{precision}")
            parsed = []
            for step in steps:
                if not isinstance(step, dict) or set(step) != {"min_bytes", "space"}:
                    raise ValueError("Each threshold needs min_bytes and space")
                size, space = _unsigned(step["min_bytes"]), step["space"]
                if space not in _SPACES or (not parsed and size != 0):
                    raise ValueError("Expected a supported space and a first threshold of zero")
                if parsed and (
                    size <= parsed[-1][0] or _SPACES.index(space) <= _SPACES.index(parsed[-1][1])
                ):
                    raise ValueError("Thresholds and execution spaces must strictly increase")
                parsed.append((size, space))
            rules[kind, precision] = tuple(parsed)
    return rules


def _install(rules, threshold=None):
    global _rules, _previous_threshold
    if _previous_threshold is not None:
        core.set_host_parallel_threshold_bytes(_previous_threshold)
        _previous_threshold = None
    if threshold is not None and "SCALUQ_HOST_PARALLEL_THRESHOLD" not in os.environ:
        _previous_threshold = core.get_host_parallel_threshold_bytes()
        core.set_host_parallel_threshold_bytes(threshold)
    _rules = rules


def _fallback(reason):
    _install({})
    warnings.warn(f"{reason}. Using the default execution space.", RuntimeWarning, stacklevel=3)
    return False


def set_profile(profile):
    """Install a profile process-wide. Pass None to restore lazy discovery."""
    if profile is None:
        _install(None)
        return False
    if not isinstance(profile, dict) or type(profile.get("schema_version")) is not int:
        raise ValueError("Expected a profile with an integer schema_version")
    if profile["schema_version"] != 1:
        return _fallback("Unsupported profile schema_version")
    env = profile.get("environment")
    if not isinstance(env, dict):
        raise ValueError("Missing profile environment")
    current = _environment()
    for key in ("default_backend", "omp_threads", "scaluq_version"):
        if type(env.get(key)) is not type(current[key]) or env[key] != current[key]:
            return _fallback(f"Profile environment mismatch for {key}")
    rules = _validate_rules(profile.get("thresholds"))
    threshold = None
    if "host_parallel_threshold_bytes" in profile:
        threshold = _unsigned(profile["host_parallel_threshold_bytes"])
    _install(rules, threshold)
    return True


def load_profile(path=None):
    """Load a JSON profile. Discovery checks SCALUQ_PROFILE before the user cache."""
    explicit = path is not None
    try:
        path = Path(path if explicit else os.getenv("SCALUQ_PROFILE") or _cache_path()).expanduser()
        with path.open(encoding="utf-8") as stream:
            return set_profile(json.load(stream))
    except (OSError, ValueError, RuntimeError) as exc:
        if explicit:
            raise
        return _fallback(f"Cannot load Scaluq profile {path} ({exc})")


@contextmanager
def use_auto_space():
    """Use automatic placement for omitted state spaces in this context."""
    token = _auto.set(True)
    try:
        yield
    finally:
        _auto.reset(token)


def _resolve_space(kind, precision, space, n_qubits, batch_size):
    if space is None:
        space = "auto" if _auto.get() else "default"
    if space != "auto":
        return space
    if _rules is None:
        load_profile()
    steps = _rules.get((kind, precision))
    if not steps:
        if _rules:
            warnings.warn(
                f"No profile for {kind}/{precision}. Using default.", RuntimeWarning, stacklevel=3
            )
        return "default"
    size = _state_bytes(kind, precision, n_qubits, batch_size)
    return next(name for limit, name in reversed(steps) if size >= limit)
