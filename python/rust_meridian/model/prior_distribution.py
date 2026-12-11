"""Prior distribution definitions compatible with `meridian.model.prior_distribution`.

Supports both lightweight built-in distribution helpers (`Normal`, `HalfNormal`,
`LogNormal`, `TruncatedNormal`, `Uniform`, `Beta`, `Gamma`, `Deterministic`) and
duck-typed TensorFlow Probability distribution instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

ScalarOrSeq = float | int | Sequence[float | int]


def _to_json_value(v: Any) -> Any:
    """Convert scalar / numpy / tensor / sequence values to plain Python float or list[float]."""
    if hasattr(v, "numpy"):
        v = v.numpy()
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    return float(v)


@dataclass(frozen=True)
class DistributionSpec:
    """Serializable prior distribution specification."""

    distribution: str
    kwargs: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "kwargs": {k: _to_json_value(v) for k, v in self.kwargs.items()},
        }


def Normal(loc: ScalarOrSeq = 0.0, scale: ScalarOrSeq = 1.0) -> DistributionSpec:
    return DistributionSpec("Normal", {"loc": loc, "scale": scale})


def HalfNormal(scale: ScalarOrSeq = 1.0) -> DistributionSpec:
    return DistributionSpec("HalfNormal", {"scale": scale})


def LogNormal(loc: ScalarOrSeq = 0.2, scale: ScalarOrSeq = 0.9) -> DistributionSpec:
    return DistributionSpec("LogNormal", {"loc": loc, "scale": scale})


def TruncatedNormal(
    loc: ScalarOrSeq = 0.8,
    scale: ScalarOrSeq = 0.8,
    low: ScalarOrSeq = 0.1,
    high: ScalarOrSeq = 10.0,
) -> DistributionSpec:
    return DistributionSpec(
        "TruncatedNormal", {"loc": loc, "scale": scale, "low": low, "high": high}
    )


def Uniform(low: ScalarOrSeq = 0.0, high: ScalarOrSeq = 1.0) -> DistributionSpec:
    return DistributionSpec("Uniform", {"low": low, "high": high})


def Beta(
    concentration1: ScalarOrSeq = 1.0, concentration0: ScalarOrSeq = 1.0
) -> DistributionSpec:
    return DistributionSpec(
        "Beta", {"concentration1": concentration1, "concentration0": concentration0}
    )


def Gamma(
    concentration: ScalarOrSeq = 1.0, rate: ScalarOrSeq = 1.0
) -> DistributionSpec:
    return DistributionSpec("Gamma", {"concentration": concentration, "rate": rate})


def Deterministic(value: ScalarOrSeq = 1.0) -> DistributionSpec:
    return DistributionSpec("Deterministic", {"value": value})


def serialize_distribution(obj: Any) -> dict[str, Any]:
    """Serialize a `DistributionSpec`, raw dict, or duck-typed TFP distribution."""
    if isinstance(obj, DistributionSpec):
        return obj.to_dict()
    if isinstance(obj, dict) and "distribution" in obj:
        return obj

    cls_name = type(obj).__name__
    param_map: dict[str, tuple[str, ...]] = {
        "Normal": ("loc", "scale"),
        "HalfNormal": ("scale",),
        "LogNormal": ("loc", "scale"),
        "TruncatedNormal": ("loc", "scale", "low", "high"),
        "Uniform": ("low", "high"),
        "Beta": ("concentration1", "concentration0"),
        "Gamma": ("concentration", "rate"),
        "Deterministic": ("loc",),
    }
    if cls_name in param_map:
        kwargs: dict[str, Any] = {}
        for attr in param_map[cls_name]:
            val = getattr(obj, attr)
            key = "value" if cls_name == "Deterministic" and attr == "loc" else attr
            kwargs[key] = _to_json_value(val)
        return {"distribution": cls_name, "kwargs": kwargs}

    raise TypeError(
        f"Unsupported prior distribution object of type '{cls_name}'. "
        "Use `rust_meridian.model.prior_distribution.{Normal,HalfNormal,LogNormal,...}` "
        "or a TFP distribution."
    )


class PriorDistribution:
    """Drop-in container for Meridian prior distributions."""

    _SUPPORTED_FIELDS = (
        "tau_g_excl_baseline",
        "knot_values",
        "gamma_c",
        "xi_c",
        "sigma",
        "roi_m",
        "beta_m",
        "eta_m",
        "alpha_m",
        "ec_m",
        "slope_m",
        "roi_rf",
        "beta_rf",
        "eta_rf",
        "alpha_rf",
        "ec_rf",
        "slope_rf",
        "beta_om",
        "eta_om",
        "alpha_om",
        "ec_om",
        "slope_om",
        "gamma_n",
        "xi_n",
    )

    def __init__(self, **priors: Any) -> None:
        self._overrides: dict[str, Any] = {}
        for key, val in priors.items():
            if val is None:
                continue
            if key not in self._SUPPORTED_FIELDS:
                raise ValueError(f"Unsupported prior parameter: '{key}'")
            self._overrides[key] = val

    def to_priors_dict(self) -> dict[str, dict[str, Any]]:
        return {k: serialize_distribution(v) for k, v in self._overrides.items()}

    def __repr__(self) -> str:
        keys = ", ".join(self._overrides.keys())
        return f"PriorDistribution({keys})"
