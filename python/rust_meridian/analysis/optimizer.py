"""Budget optimizer compatible with `meridian.analysis.optimizer.BudgetOptimizer`."""

from __future__ import annotations

import json
import warnings
from typing import Any

from ..model.model import Meridian


class _OptimizedArray:
    """Lightweight array view mirroring `optimized_data['incremental_outcome'].sel(metric='mean').sum()`."""

    def __init__(self, values: list[float]) -> None:
        self._values = values

    def sel(self, metric: str = "mean") -> _OptimizedArray:
        _ = metric
        return self

    def sum(self) -> float:
        return float(sum(self._values))

    def to_list(self) -> list[float]:
        return list(self._values)


class OptimizationResults:
    """Result container mirroring `meridian.analysis.optimizer.OptimizationResults`."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.raw = raw
        allocations = raw.get("allocations", [])
        self.optimal_total_outcome: float = float(raw["optimal_total_outcome"])
        self.optimal_total_spend: float = float(raw["optimal_total_spend"])
        self.optimized_data: dict[str, _OptimizedArray] = {
            "incremental_outcome": _OptimizedArray(
                [float(c["optimal_expected_outcome"]) for c in allocations]
            ),
            "spend": _OptimizedArray([float(c["optimal_spend"]) for c in allocations]),
        }

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw)


class BudgetOptimizer:
    """Drop-in replacement for `meridian.analysis.optimizer.BudgetOptimizer`."""

    def __init__(self, meridian: Meridian) -> None:
        self._meridian = meridian

    def optimize(
        self,
        fixed_budget: bool = True,
        budget: float | None = None,
        target_roi: float | None = None,
        target_mroi: float | None = None,
        step: float = 0.05,
        min_multiplier: float = 0.0,
        max_multiplier: float = 2.0,
        budget_bins: int = 1000,
        **_ignored_kwargs: Any,
    ) -> OptimizationResults:
        """Run dynamic-programming budget optimization over the precomputed response grid."""
        if _ignored_kwargs:
            warnings.warn(
                f"Unsupported argument(s) ignored in BudgetOptimizer.optimize(): {sorted(_ignored_kwargs)}",
                UserWarning,
                stacklevel=2,
            )
        fitted = self._meridian.fitted_model
        if fixed_budget:
            raw_json = fitted.optimize_json(
                fixed_budget=budget,
                target_roi=None,
                target_mroi=None,
                step=float(step),
                min_multiplier=float(min_multiplier),
                max_multiplier=float(max_multiplier),
                budget_bins=int(budget_bins),
            )
        else:
            raw_json = fitted.optimize_json(
                fixed_budget=None,
                target_roi=target_roi,
                target_mroi=target_mroi,
                step=float(step),
                min_multiplier=float(min_multiplier),
                max_multiplier=float(max_multiplier),
                budget_bins=int(budget_bins),
            )
        return OptimizationResults(json.loads(raw_json))
