"""Core `Meridian` model class compatible with `meridian.model.model.Meridian`."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from typing import Any

from .._backend import get_native
from ..data.load import InputData
from .spec import ModelSpec


@dataclass
class ModelContext:
    """Lightweight context handle mirroring `Meridian.model_context`."""

    input_data: InputData
    model_spec: ModelSpec
    meridian: Meridian


class InferenceDataWrapper:
    """Inference data handle mirroring `Meridian.inference_data` with optional xarray/ArviZ export."""

    def __init__(
        self,
        fitted_model: Any | None = None,
        prior_draws: list[dict[str, Any]] | None = None,
    ) -> None:
        self.fitted_model = fitted_model
        self.prior = prior_draws
        self._posterior_cache: dict[str, Any] | None = None

    @property
    def has_posterior(self) -> bool:
        return self.fitted_model is not None

    @property
    def has_prior(self) -> bool:
        return self.prior is not None

    def posterior_dict(self) -> dict[str, Any]:
        """Return posterior draws organized by parameter name with shape `(n_chains, n_draws, ...)`."""
        if self.fitted_model is None:
            raise RuntimeError("No posterior draws available. Call `sample_posterior()` first.")
        if self._posterior_cache is not None:
            return self._posterior_cache

        raw = json.loads(self.fitted_model.posterior_draws_json())
        chains: list[list[dict[str, Any]]] = raw["chains"]
        coords = {
            "geo": raw["geos"],
            "media_channel": raw["media_channels"],
            "control_variable": raw["control_variables"],
            "rf_channel": raw["rf_channels"],
            "organic_media_channel": raw["organic_media_channels"],
            "non_media_treatment": raw["non_media_treatments"],
        }

        param_keys = [
            "tau_g",
            "knot_values",
            "gamma_c",
            "xi_c",
            "sigma",
            "roi_m",
            "eta_m",
            "alpha_m",
            "ec_m",
            "slope_m",
            "beta_m",
            "roi_rf",
            "eta_rf",
            "alpha_rf",
            "ec_rf",
            "slope_rf",
            "beta_rf",
            "beta_om",
            "alpha_om",
            "ec_om",
            "gamma_n",
            "xi_n",
        ]
        posterior: dict[str, list[list[Any]]] = {}
        if chains and chains[0]:
            for key in param_keys:
                sample_val = chains[0][0].get(key)
                if sample_val is None or (isinstance(sample_val, list) and len(sample_val) == 0):
                    continue
                posterior[key] = [[draw[key] for draw in chain] for chain in chains]

        self._posterior_cache = {"posterior": posterior, "coords": coords}
        return self._posterior_cache

    def to_xarray(self) -> Any:
        """Convert posterior chains to an `xarray.Dataset` (requires `xarray` and `numpy`)."""
        try:
            import numpy as np
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "to_xarray() requires `xarray` and `numpy`. Install with `pip install xarray numpy`."
            ) from exc

        data = self.posterior_dict()
        posterior = data["posterior"]
        coords_meta = data["coords"]

        dim_map = {
            "tau_g": ("geo",),
            "knot_values": ("knot",),
            "gamma_c": ("control_variable",),
            "xi_c": ("control_variable",),
            "sigma": ("sigma_dim",),
            "roi_m": ("media_channel",),
            "eta_m": ("media_channel",),
            "alpha_m": ("media_channel",),
            "ec_m": ("media_channel",),
            "slope_m": ("media_channel",),
            "beta_m": ("media_channel",),
            "roi_rf": ("rf_channel",),
            "eta_rf": ("rf_channel",),
            "alpha_rf": ("rf_channel",),
            "ec_rf": ("rf_channel",),
            "slope_rf": ("rf_channel",),
            "beta_rf": ("rf_channel",),
            "beta_om": ("organic_media_channel",),
            "alpha_om": ("organic_media_channel",),
            "ec_om": ("organic_media_channel",),
            "gamma_n": ("non_media_treatment",),
            "xi_n": ("non_media_treatment",),
        }

        data_vars = {}
        used_dims: set[str] = set()
        n_chains = 0
        n_draws = 0
        for name, values in posterior.items():
            arr = np.asarray(values, dtype=np.float64)
            n_chains, n_draws = arr.shape[0], arr.shape[1]
            extra_dims = dim_map.get(name, ())
            dims = ("chain", "draw") + extra_dims[: max(0, arr.ndim - 2)]
            used_dims.update(dims)
            data_vars[name] = (dims, arr)

        ds_coords: dict[str, Any] = {
            "chain": np.arange(n_chains),
            "draw": np.arange(n_draws),
        }
        for cname, cvals in coords_meta.items():
            if cname in used_dims and cvals:
                ds_coords[cname] = cvals

        return xr.Dataset(data_vars=data_vars, coords=ds_coords)

    def to_arviz(self) -> Any:
        """Convert posterior chains to an `arviz.InferenceData` (requires `arviz`)."""
        try:
            import arviz as az
        except ImportError as exc:
            raise ImportError(
                "to_arviz() requires `arviz`. Install with `pip install arviz`."
            ) from exc

        return az.InferenceData(posterior=self.to_xarray())


class Meridian:
    """Drop-in replacement for `meridian.model.model.Meridian` powered by Rust."""

    def __init__(
        self,
        input_data: InputData,
        model_spec: ModelSpec | None = None,
    ) -> None:
        self.input_data = input_data
        self.model_spec = model_spec or ModelSpec()
        self._fitted_model: Any | None = None
        self._prior_draws: list[dict[str, Any]] | None = None
        self._inference_data = InferenceDataWrapper()

    @property
    def model_context(self) -> ModelContext:
        return ModelContext(
            input_data=self.input_data,
            model_spec=self.model_spec,
            meridian=self,
        )

    @property
    def inference_data(self) -> InferenceDataWrapper:
        return self._inference_data

    @property
    def fitted_model(self) -> Any:
        if self._fitted_model is None:
            raise RuntimeError(
                "Model has not been fitted yet. Call `sample_posterior(...)` first."
            )
        return self._fitted_model

    def sample_prior(self, n_draws: int = 500, seed: int = 42) -> list[dict[str, Any]]:
        """Draw independent samples from the prior distribution."""
        native = get_native()
        raw = native.sample_prior_json(
            self.input_data.csv_path,
            self.input_data.data_config_json,
            spec_json=self.model_spec.to_json(),
            n_draws=int(n_draws),
            seed=int(seed),
        )
        self._prior_draws = json.loads(raw)
        self._inference_data = InferenceDataWrapper(
            fitted_model=self._fitted_model,
            prior_draws=self._prior_draws,
        )
        return self._prior_draws

    def sample_posterior(
        self,
        n_chains: int = 4,
        n_adapt: int = 500,
        n_burnin: int = 0,
        n_keep: int = 500,
        seed: int = 42,
        max_tree_depth: int = 10,
        target_accept_prob: float = 0.85,
        **_ignored_kwargs: Any,
    ) -> InferenceDataWrapper:
        """Fit the model via parallel Rust NUTS (GIL released)."""
        if _ignored_kwargs:
            warnings.warn(
                f"Unsupported argument(s) ignored in Meridian.sample_posterior(): {sorted(_ignored_kwargs)}",
                UserWarning,
                stacklevel=2,
            )
        native = get_native()
        warmup = int(n_adapt) + int(n_burnin)
        self._fitted_model = native.fit_csv(
            self.input_data.csv_path,
            self.input_data.data_config_json,
            spec_json=self.model_spec.to_json(),
            chains=int(n_chains),
            warmup=warmup,
            draws=int(n_keep),
            max_tree_depth=int(max_tree_depth),
            target_accept=float(target_accept_prob),
            seed=int(seed),
        )
        self._inference_data = InferenceDataWrapper(
            fitted_model=self._fitted_model,
            prior_draws=self._prior_draws,
        )
        return self._inference_data

    def save_json(self, path: str) -> None:
        """Persist the fitted model to JSON for later analysis or optimization."""
        self.fitted_model.save_json(path)
