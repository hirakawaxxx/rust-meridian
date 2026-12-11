"""Model specification compatible with `meridian.model.spec.ModelSpec`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from .prior_distribution import PriorDistribution


@dataclass
class ModelSpec:
    """Drop-in replacement for `meridian.model.spec.ModelSpec`."""

    prior: PriorDistribution = field(default_factory=PriorDistribution)
    media_effects_dist: str = "log_normal"
    hill_before_adstock: bool = False
    max_lag: int = 8
    unique_sigma_for_each_geo: bool = False
    media_prior_type: str | None = None
    rf_prior_type: str | None = None
    paid_media_prior_type: str | None = None
    knots: int | Sequence[int] | None = None
    baseline_geo: int | None = None
    adstock_decay_spec: str = "geometric"

    def to_spec_dict(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_lag": int(self.max_lag),
            "media_effects_dist": self.media_effects_dist,
            "hill_before_adstock": bool(self.hill_before_adstock),
            "unique_sigma_for_each_geo": bool(self.unique_sigma_for_each_geo),
            "adstock_decay_spec": self.adstock_decay_spec,
        }
        if self.knots is not None:
            kwargs["knots"] = (
                int(self.knots)
                if isinstance(self.knots, int)
                else [int(k) for k in self.knots]
            )
        if self.baseline_geo is not None:
            kwargs["baseline_geo"] = int(self.baseline_geo)

        eff_media_prior = self.media_prior_type or self.paid_media_prior_type
        if eff_media_prior is not None:
            kwargs["media_prior_type"] = eff_media_prior

        eff_rf_prior = self.rf_prior_type or self.paid_media_prior_type
        if eff_rf_prior is not None:
            kwargs["rf_prior_type"] = eff_rf_prior

        out: dict[str, Any] = {"model_spec_kwargs": kwargs}
        priors_dict = self.prior.to_priors_dict()
        if priors_dict:
            out["priors"] = priors_dict
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_spec_dict())
