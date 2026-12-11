"""End-to-end tests for the Google Meridian Drop-in Python compatibility API."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PY_SRC = str(REPO_ROOT / "python")
if PY_SRC not in sys.path:
    sys.path.insert(0, PY_SRC)

import rust_meridian
from rust_meridian.analysis import analyzer, optimizer
from rust_meridian.data import load
from rust_meridian.model import model, prior_distribution, spec


class _FakeTfpLogNormal:
    """Mimics `tfp.distributions.LogNormal` for duck-typed prior serialization tests."""

    __name__ = "LogNormal"

    def __init__(self, loc: float, scale: float) -> None:
        self.loc = loc
        self.scale = scale


_FakeTfpLogNormal.__name__ = "LogNormal"
_FakeTfpLogNormal.__qualname__ = "LogNormal"


class TestDropInMeridianApi(unittest.TestCase):
    def test_prior_distribution_serialization_and_tfp_duck_typing(self) -> None:
        tfp_like = _FakeTfpLogNormal(0.3, 0.7)
        prior = prior_distribution.PriorDistribution(
            roi_m=tfp_like,
            alpha_m=prior_distribution.Beta(1.0, 3.0),
            gamma_c=prior_distribution.Normal(0.0, 2.0),
        )
        ms = spec.ModelSpec(prior=prior, max_lag=4, knots=5)
        parsed = json.loads(ms.to_json())
        self.assertEqual(parsed["model_spec_kwargs"]["max_lag"], 4)
        self.assertEqual(parsed["model_spec_kwargs"]["knots"], 5)
        self.assertEqual(parsed["priors"]["roi_m"]["distribution"], "LogNormal")
        self.assertAlmostEqual(parsed["priors"]["roi_m"]["kwargs"]["loc"], 0.3)
        self.assertEqual(parsed["priors"]["alpha_m"]["distribution"], "Beta")

    def test_end_to_end_meridian_workflow_and_install_as_meridian(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rust_meridian_dropin_") as tmp:
            csv_path = os.path.join(tmp, "sample.csv")
            cfg_path = os.path.join(tmp, "data_config.json")
            rust_meridian.generate_sample_csv(csv_path, cfg_path, 3, 26, 42)
            cfg = json.loads(Path(cfg_path).read_text())

            # Test official-style CsvDataLoader + ModelSpec + Meridian + Analyzer + BudgetOptimizer
            cols = cfg["coord_to_columns"]
            loader = load.CsvDataLoader(
                csv_path=csv_path,
                kpi_type="revenue",
                coord_to_columns=load.CoordToColumns(
                    geo=cols["geo"],
                    time=cols["time"],
                    kpi=cols["kpi"],
                    population=cols["population"],
                    controls=cols["controls"],
                    media=cols["media"],
                    media_spend=cols["media_spend"],
                ),
                media_to_channel=cfg["media_to_channel"],
                media_spend_to_channel=cfg["media_spend_to_channel"],
            )
            input_data = loader.load()

            model_spec = spec.ModelSpec(max_lag=4, knots=4)
            mmm = model.Meridian(input_data=input_data, model_spec=model_spec)

            prior_draws = mmm.sample_prior(n_draws=20, seed=7)
            self.assertEqual(len(prior_draws), 20)
            self.assertTrue(mmm.inference_data.has_prior)

            mmm.sample_posterior(n_chains=2, n_adapt=100, n_burnin=0, n_keep=100, seed=42)
            self.assertTrue(mmm.inference_data.has_posterior)

            # Both Analyzer(mmm) and Analyzer(model_context=..., inference_data=...) must work
            an = analyzer.Analyzer(
                model_context=mmm.model_context, inference_data=mmm.inference_data
            )
            ds = an.summary_metrics(confidence_level=0.9, include_prior=False)
            post = ds.sel(distribution="posterior")
            self.assertEqual(len(post.channel.values), 2)
            for ch in post.channel.values:
                roi_mean = float(post.sel(channel=ch)["roi"].sel(metric="mean"))
                self.assertGreater(roi_mean, 0.0)

            csv_out = an.channel_metrics_csv()
            self.assertIn("channel,roi_mean", csv_out)

            opt_res = optimizer.BudgetOptimizer(mmm).optimize(fixed_budget=True, step=0.1)
            opt_sum = float(
                opt_res.optimized_data["incremental_outcome"].sel(metric="mean").sum()
            )
            self.assertGreater(opt_sum, 0.0)
            self.assertAlmostEqual(opt_sum, opt_res.optimal_total_outcome, places=4)

            # Test install_as_meridian() global alias
            rust_meridian.install_as_meridian()
            from meridian.analysis import analyzer as m_analyzer  # type: ignore
            from meridian.model import model as m_model  # type: ignore

            self.assertIs(m_model.Meridian, model.Meridian)
            self.assertIs(m_analyzer.Analyzer, analyzer.Analyzer)

            # Unsupported confidence_level / include_prior must raise NotImplementedError
            with self.assertRaises(NotImplementedError):
                an.summary_metrics(confidence_level=0.95)
            with self.assertRaises(NotImplementedError):
                an.summary_metrics(include_prior=True)

            # Unknown kwargs must emit UserWarning
            with self.assertWarns(UserWarning):
                an.summary_metrics(selected_times=["2024-01-01"])

    def test_rf_channel_included_in_analysis_and_optimization(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rust_meridian_rf_") as tmp:
            csv_path = os.path.join(tmp, "sample_rf.csv")
            cfg_path = os.path.join(tmp, "data_config_rf.json")
            rust_meridian.generate_sample_csv(
                csv_path, cfg_path, 3, 24, 7, 2, 1, 1, 0, 0
            )
            cfg = json.loads(Path(cfg_path).read_text())
            cols = cfg["coord_to_columns"]
            loader = load.CsvDataLoader(
                csv_path=csv_path,
                coord_to_columns=load.CoordToColumns(**cols),
                media_to_channel=cfg["media_to_channel"],
                media_spend_to_channel=cfg["media_spend_to_channel"],
                reach_to_channel=cfg["reach_to_channel"],
                frequency_to_channel=cfg["frequency_to_channel"],
                rf_spend_to_channel=cfg["rf_spend_to_channel"],
            )
            mmm = model.Meridian(loader.load(), spec.ModelSpec(max_lag=4, knots=4))
            mmm.sample_posterior(n_chains=2, n_adapt=80, n_burnin=0, n_keep=80, seed=7)
            post = analyzer.Analyzer(mmm).summary_metrics().sel(distribution="posterior")
            self.assertIn("rf_channel_0", post.channel.values)
            self.assertEqual(len(post.channel.values), 3)
            opt = optimizer.BudgetOptimizer(mmm).optimize(fixed_budget=True, step=0.2)
            self.assertEqual(len(opt.to_dict()["allocations"]), 3)


if __name__ == "__main__":
    unittest.main()
