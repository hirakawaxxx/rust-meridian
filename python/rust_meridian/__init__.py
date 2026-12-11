"""`rust_meridian` — High-Performance Rust Bayesian MMM with Google Meridian Drop-in API.

Drop-in usage:
    import rust_meridian as meridian
    from rust_meridian.data import load
    from rust_meridian.model import model, spec
    from rust_meridian.analysis import analyzer, optimizer

Or alias `meridian` globally before importing existing code:
    import rust_meridian
    rust_meridian.install_as_meridian()
"""

from __future__ import annotations

import sys
from typing import Any

from . import analysis, data, model
from ._backend import get_native


def __getattr__(name: str) -> Any:
    """Lazily forward low-level PyO3 exports (`fit_csv`, `FittedModel`, etc.)."""
    if name == "_native":
        raise AttributeError(name)
    native = get_native()
    if hasattr(native, name):
        return getattr(native, name)
    raise AttributeError(f"module 'rust_meridian' has no attribute '{name}'")


def install_as_meridian() -> None:
    """Register `rust_meridian` submodules under `sys.modules['meridian.*']`.

    Allows existing scripts using `from meridian.model import model, spec` to
    run on `rust_meridian` without modifying downstream imports.
    """
    mapping = {
        "meridian": sys.modules[__name__],
        "meridian.data": data,
        "meridian.data.load": data.load,
        "meridian.model": model,
        "meridian.model.model": model.model,
        "meridian.model.spec": model.spec,
        "meridian.model.prior_distribution": model.prior_distribution,
        "meridian.analysis": analysis,
        "meridian.analysis.analyzer": analysis.analyzer,
        "meridian.analysis.optimizer": analysis.optimizer,
    }
    sys.modules.update(mapping)


__all__ = [
    "data",
    "model",
    "analysis",
    "install_as_meridian",
    "get_native",
]
