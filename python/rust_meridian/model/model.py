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
    """Lightweight inference data handle mirroring `Meridian.inference_data`."""

    def __init__(
        self,
        fitted_model: Any | None = None,
        prior_draws: list[dict[str, Any]] | None = None,
    ) -> None:
        self.fitted_model = fitted_model
        self.prior = prior_draws

    @property
    def has_posterior(self) -> bool:
        return self.fitted_model is not None

    @property
    def has_prior(self) -> bool:
        return self.prior is not None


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
