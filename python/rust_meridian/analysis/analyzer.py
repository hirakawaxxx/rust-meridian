"""Posterior analyzer compatible with `meridian.analysis.analyzer.Analyzer`."""

from __future__ import annotations

import json
import warnings
from typing import Any

from ..model.model import InferenceDataWrapper, Meridian, ModelContext


class _MetricValue:
    """Scalar/dict selector mirroring `xarray.DataArray.sel(metric=...)`."""

    def __init__(self, values: dict[str, float]) -> None:
        self._values = values

    def sel(self, metric: str) -> float:
        return float(self._values[metric])

    def __getitem__(self, key: str) -> float:
        return float(self._values[key])

    def to_dict(self) -> dict[str, float]:
        return dict(self._values)

    def __repr__(self) -> str:
        return f"MetricValue({self._values})"


class _ChannelSlice:
    """Channel view mirroring `ds.sel(distribution='posterior').sel(channel=ch)`."""

    def __init__(self, channel_data: dict[str, Any]) -> None:
        self._data = channel_data

    def __getitem__(self, key: str) -> _MetricValue:
        if key not in self._data:
            raise KeyError(f"Unknown metric key: '{key}'")
        raw = self._data[key]
        if isinstance(raw, dict):
            return _MetricValue(
                {
                    "mean": raw.get("mean", 0.0),
                    "median": raw.get("median", raw.get("mean", 0.0)),
                    "ci_lo": raw.get("q05", raw.get("ci_lo", 0.0)),
                    "ci_hi": raw.get("q95", raw.get("ci_hi", 0.0)),
                }
            )
        return _MetricValue({"mean": float(raw), "median": float(raw), "ci_lo": float(raw), "ci_hi": float(raw)})


class _DistributionSlice:
    """Distribution view mirroring `ds.sel(distribution='posterior')`."""

    def __init__(self, channels: dict[str, dict[str, Any]]) -> None:
        self._channels = channels

    @property
    def channel(self) -> _ChannelCoord:
        return _ChannelCoord(list(self._channels.keys()))

    def sel(self, channel: str) -> _ChannelSlice:
        if channel not in self._channels:
            raise KeyError(f"Unknown channel: '{channel}'")
        return _ChannelSlice(self._channels[channel])

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return dict(self._channels)


class _ChannelCoord:
    def __init__(self, names: list[str]) -> None:
        self.values = names


class SummaryMetrics:
    """Lightweight `xarray.Dataset`-compatible wrapper returned by `Analyzer.summary_metrics()`."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.raw_report = report
        self._posterior: dict[str, dict[str, Any]] = {}
        for ch in report.get("channels", []):
            self._posterior[ch["channel_name"]] = {
                "roi": ch["roi"],
                "mroi": ch["mroi"],
                "incremental_outcome": ch["incremental_outcome"],
                "pct_of_contribution": ch["contribution_share"],
                "spend": ch["total_spend"],
            }

    @property
    def channel(self) -> _ChannelCoord:
        return _ChannelCoord(list(self._posterior.keys()))

    def sel(
        self,
        distribution: str | None = None,
        channel: str | None = None,
    ) -> Any:
        if distribution is not None and distribution != "posterior":
            raise KeyError(f"Only distribution='posterior' is available (got '{distribution}')")
        view = _DistributionSlice(self._posterior)
        if channel is not None:
            return view.sel(channel)
        return view

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw_report)

    def to_dataframe(self) -> Any:
        """Return a `pandas.DataFrame` of per-channel posterior summary metrics."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "to_dataframe() requires `pandas`. Install with `pip install pandas`."
            ) from exc

        rows = []
        for ch in self.raw_report.get("channels", []):
            rows.append(
                {
                    "channel": ch["channel_name"],
                    "spend": ch["total_spend"],
                    "spend_share": ch["spend_share"],
                    "roi_mean": ch["roi"]["mean"],
                    "roi_ci_lo": ch["roi"]["q05"],
                    "roi_ci_hi": ch["roi"]["q95"],
                    "mroi_mean": ch["mroi"]["mean"],
                    "incremental_outcome_mean": ch["incremental_outcome"]["mean"],
                    "pct_of_contribution_mean": ch["contribution_share"]["mean"],
                }
            )
        return pd.DataFrame(rows)

    def to_xarray(self) -> Any:
        """Return an official-Meridian-compatible `xarray.Dataset` with coords `(distribution, channel, metric)`."""
        try:
            import numpy as np
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "to_xarray() requires `xarray` and `numpy`. Install with `pip install xarray numpy`."
            ) from exc

        channels = list(self._posterior.keys())
        metrics = ["mean", "median", "ci_lo", "ci_hi"]

        def _extract_grid(key: str) -> Any:
            mat = np.zeros((1, len(channels), len(metrics)), dtype=np.float64)
            for ci, ch_name in enumerate(channels):
                raw = self._posterior[ch_name][key]
                if isinstance(raw, dict):
                    mat[0, ci, 0] = float(raw.get("mean", 0.0))
                    mat[0, ci, 1] = float(raw.get("median", raw.get("mean", 0.0)))
                    mat[0, ci, 2] = float(raw.get("q05", 0.0))
                    mat[0, ci, 3] = float(raw.get("q95", 0.0))
                else:
                    mat[0, ci, :] = float(raw)
            return mat

        return xr.Dataset(
            data_vars={
                "roi": (("distribution", "channel", "metric"), _extract_grid("roi")),
                "mroi": (("distribution", "channel", "metric"), _extract_grid("mroi")),
                "incremental_outcome": (
                    ("distribution", "channel", "metric"),
                    _extract_grid("incremental_outcome"),
                ),
                "pct_of_contribution": (
                    ("distribution", "channel", "metric"),
                    _extract_grid("pct_of_contribution"),
                ),
                "spend": (
                    ("channel",),
                    np.asarray(
                        [float(self._posterior[ch]["spend"]) for ch in channels],
                        dtype=np.float64,
                    ),
                ),
            },
            coords={
                "distribution": ["posterior"],
                "channel": channels,
                "metric": metrics,
            },
        )


class Analyzer:
    """Drop-in replacement for `meridian.analysis.analyzer.Analyzer`."""

    def __init__(
        self,
        meridian_or_context: Meridian | ModelContext | None = None,
        *,
        model_context: ModelContext | None = None,
        inference_data: InferenceDataWrapper | None = None,
    ) -> None:
        fitted = None
        if isinstance(meridian_or_context, Meridian):
            fitted = meridian_or_context.fitted_model
        elif isinstance(meridian_or_context, ModelContext):
            fitted = meridian_or_context.meridian.fitted_model
        elif inference_data is not None and inference_data.fitted_model is not None:
            fitted = inference_data.fitted_model
        elif model_context is not None:
            fitted = model_context.meridian.fitted_model

        if fitted is None:
            raise ValueError(
                "Analyzer requires a fitted `Meridian` instance or `(model_context, inference_data)`."
            )
        self._fitted_model = fitted
        self._cached_report: dict[str, Any] | None = None

    def _get_report(self, marginal_step: float = 0.01) -> dict[str, Any]:
        if self._cached_report is None or marginal_step != 0.01:
            report = json.loads(self._fitted_model.analyze_json(float(marginal_step)))
            if marginal_step == 0.01:
                self._cached_report = report
            return report
        return self._cached_report

    def summary_metrics(
        self,
        confidence_level: float = 0.9,
        include_prior: bool = False,
        marginal_step: float = 0.01,
        return_xarray: bool | None = None,
        **_ignored_kwargs: Any,
    ) -> Any:
        """Compute posterior channel summary metrics (ROI, mROI, incremental outcome, share).

        Returns an `xarray.Dataset` if `xarray` is installed (unless `return_xarray=False`),
        or a lightweight `SummaryMetrics` object supporting the same `.sel(...)` interface.
        """
        if abs(float(confidence_level) - 0.9) > 1e-9:
            raise NotImplementedError(
                f"rust_meridian currently supports confidence_level=0.9 only (got {confidence_level})."
            )
        if include_prior:
            raise NotImplementedError(
                "include_prior=True is not yet supported in summary_metrics()."
            )
        if _ignored_kwargs:
            warnings.warn(
                f"Unsupported argument(s) ignored in Analyzer.summary_metrics(): {sorted(_ignored_kwargs)}",
                UserWarning,
                stacklevel=2,
            )
        summary = SummaryMetrics(self._get_report(marginal_step=marginal_step))
        if return_xarray is True:
            return summary.to_xarray()
        if return_xarray is None:
            try:
                return summary.to_xarray()
            except ImportError:
                return summary
        return summary

    def diagnostics(self) -> dict[str, Any]:
        """Return Split R-hat, Bulk ESS, and divergence diagnostics."""
        return dict(self._get_report()["diagnostics"])

    def roi(self) -> dict[str, dict[str, float]]:
        """Return posterior ROI summary per channel."""
        return {
            ch["channel_name"]: dict(ch["roi"])
            for ch in self._get_report().get("channels", [])
        }

    def marginal_roi(self, marginal_step: float = 0.01) -> dict[str, dict[str, float]]:
        """Return posterior mROI summary per channel."""
        return {
            ch["channel_name"]: dict(ch["mroi"])
            for ch in self._get_report(marginal_step=marginal_step).get("channels", [])
        }

    def incremental_outcome(self) -> dict[str, dict[str, float]]:
        """Return posterior incremental outcome summary per channel."""
        return {
            ch["channel_name"]: dict(ch["incremental_outcome"])
            for ch in self._get_report().get("channels", [])
        }

    def channel_metrics_csv(self, marginal_step: float = 0.01) -> str:
        """Return `channel_metrics.csv` text (90% credible intervals)."""
        return str(self._fitted_model.channel_metrics_csv(float(marginal_step)))
