"""E2E tests for mmm-studio compatibility, posterior draw export, and optional xarray/ArviZ output."""

from __future__ import annotations

import csv
import io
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
from rust_meridian.model import model, spec


class TestMmmStudioAndInferenceDataCompat(unittest.TestCase):
    def test_mmm_studio_full_workflow_and_model_reload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rust_meridian_studio_") as tmp:
            csv_path = os.path.join(tmp, "studio_sample.csv")
            cfg_path = os.path.join(tmp, "data_config.json")
            model_path = os.path.join(tmp, "fitted_model.json")

            # Generate full-feature dataset (2 paid media, 2 controls, 1 R&F, 1 organic, 1 promo)
            rust_meridian.generate_sample_csv(csv_path, cfg_path, 3, 24, 123, 2, 2, 1, 1, 1)
            cfg = json.loads(Path(cfg_path).read_text())
            cols = cfg["coord_to_columns"]

            loader = load.CsvDataLoader(
                csv_path=csv_path,
                kpi_type="revenue",
                coord_to_columns=load.CoordToColumns(**cols),
                media_to_channel=cfg["media_to_channel"],
                media_spend_to_channel=cfg["media_spend_to_channel"],
                reach_to_channel=cfg["reach_to_channel"],
                frequency_to_channel=cfg["frequency_to_channel"],
                rf_spend_to_channel=cfg["rf_spend_to_channel"],
            )
            mmm = model.Meridian(
                input_data=loader.load(),
                model_spec=spec.ModelSpec(max_lag=4, knots=4, media_effects_dist="log_normal"),
            )
            mmm.sample_posterior(n_chains=2, n_adapt=80, n_burnin=0, n_keep=60, seed=123)

            # 1. Verify posterior_dict() structure for ArviZ / xarray export
            post_bundle = mmm.inference_data.posterior_dict()
            posterior = post_bundle["posterior"]
            coords = post_bundle["coords"]
            self.assertEqual(len(coords["geo"]), 3)
            self.assertEqual(len(coords["media_channel"]), 2)
            self.assertEqual(len(coords["control_variable"]), 2)
            self.assertEqual(len(coords["rf_channel"]), 1)
            self.assertEqual(len(coords["organic_media_channel"]), 1)
            self.assertEqual(len(coords["non_media_treatment"]), 1)

            # Shape check: (n_chains=2, n_draws=60, ...)
            self.assertEqual(len(posterior["roi_m"]), 2)
            self.assertEqual(len(posterior["roi_m"][0]), 60)
            self.assertEqual(len(posterior["roi_m"][0][0]), 2)
            self.assertEqual(len(posterior["xi_c"][0][0]), 2)
            self.assertEqual(len(posterior["roi_rf"][0][0]), 1)
            self.assertEqual(len(posterior["gamma_n"][0][0]), 1)

            # 2. Verify mmm-studio diagnostics & channel_metrics.csv schema
            an = analyzer.Analyzer(mmm)
            diag = an.diagnostics()
            self.assertIn("max_r_hat", diag)
            self.assertIn("max_r_hat_parameter", diag)
            self.assertIsNotNone(diag["max_r_hat_parameter"])

            csv_text = an.channel_metrics_csv()
            rows = list(csv.DictReader(io.StringIO(csv_text)))
            self.assertEqual(len(rows), 3)  # 2 paid media + 1 R&F
            expected_cols = {
                "channel",
                "roi_mean",
                "roi_ci_lo",
                "roi_ci_hi",
                "incremental_outcome_mean",
                "pct_of_contribution_mean",
            }
            self.assertTrue(expected_cols.issubset(set(rows[0].keys())))

            # 3. Verify all 3 optimization scenarios
            opt = optimizer.BudgetOptimizer(mmm)
            res_fixed = opt.optimize(fixed_budget=True, step=0.2)
            self.assertGreater(res_fixed.optimal_total_outcome, 0.0)
            res_roi = opt.optimize(fixed_budget=False, target_roi=0.05, step=0.2)
            self.assertGreaterEqual(res_roi.optimal_total_outcome, 0.0)
            res_mroi = opt.optimize(fixed_budget=False, target_mroi=0.01, step=0.2)
            self.assertGreaterEqual(res_mroi.optimal_total_outcome, 0.0)

            # 4. Verify save_json / load_json reload round-trip
            mmm.save_json(model_path)
            reloaded = rust_meridian.FittedModel.load_json(model_path)
            reloaded_report = json.loads(reloaded.analyze_json(0.01))
            self.assertEqual(len(reloaded_report["channels"]), 3)

            # 5. Verify optional xarray / arviz behavior (real check if installed, clean ImportError otherwise)
            try:
                import xarray as xr

                ds_post = mmm.inference_data.to_xarray()
                self.assertIsInstance(ds_post, xr.Dataset)
                self.assertEqual(ds_post["roi_m"].shape, (2, 60, 2))
                ds_sum = an.summary_metrics(return_xarray=True)
                self.assertIsInstance(ds_sum, xr.Dataset)
                self.assertIn("roi", ds_sum.data_vars)
            except ImportError:
                with self.assertRaises(ImportError):
                    mmm.inference_data.to_xarray()


if __name__ == "__main__":
    unittest.main()
