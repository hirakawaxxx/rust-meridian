"""Unit tests for serde spike metric validation and failure reporting."""

from __future__ import annotations

import runpy
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.serde_spike import validation
from scripts.serde_spike.validation import check_mean, run_steps


class TestCheckMean(unittest.TestCase):
    def test_accepts_within_tolerance_and_near_zero(self) -> None:
        check_mean("paid_search", "roi", 0.42, 0.42 + 5e-7)
        check_mean("display", "incremental_outcome", 12_345.6, 12_345.6 + 0.05)
        check_mean("ch", "roi", 0.0, 5e-7)

    def test_rejects_mismatch_including_same_rounded_display(self) -> None:
        roi_off, roi_rust = 1.23451, 1.23454
        self.assertEqual(f"{roi_off:.4f}", f"{roi_rust:.4f}")
        with self.assertRaises(ValueError) as ctx:
            check_mean("video", "roi", roi_off, roi_rust)
        msg = str(ctx.exception)
        self.assertIn("video", msg)
        self.assertIn("roi", msg)

        incr_off, incr_rust = 99.95, 100.04
        self.assertEqual(f"{incr_off:.1f}", f"{incr_rust:.1f}")
        with self.assertRaises(ValueError):
            check_mean("email", "incremental_outcome", incr_off, incr_rust)

        with self.assertRaises(ValueError):
            check_mean("paid_search", "roi", 0.12, 0.13)

    def test_rejects_non_finite(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_mean("ch", "roi", bad, bad)


class TestRunSteps(unittest.TestCase):
    def test_all_success_returns_zero(self) -> None:
        self.assertEqual(run_steps([("a", lambda: None), ("b", lambda: 0)]), 0)

    def test_failure_logs_error_runs_later_steps_returns_one(self) -> None:
        ran: list[str] = []

        def fail() -> None:
            raise ValueError("step failed")

        def later() -> None:
            ran.append("ok")

        with self.assertLogs(
            "scripts.serde_spike.validation", level="ERROR"
        ) as captured:
            code = run_steps([("report", fail), ("later", later)])
        self.assertEqual(code, 1)
        self.assertEqual(ran, ["ok"])
        text = "\n".join(captured.output)
        self.assertIn("[FAIL] report", text)
        self.assertIn("step failed", text)


class TestDownstreamScript(unittest.TestCase):
    def test_analyzer_failure_still_runs_eda_and_exits_one(self) -> None:
        script = (
            Path(__file__).resolve().parents[2] / "scripts/serde_spike/03_downstream.py"
        )
        modules = {
            name: MagicMock()
            for name in (
                "common",
                "rust_meridian.data",
                "rust_meridian.model",
                "meridian.model",
                "meridian.schema.serde",
                "meridian.analysis",
            )
        }
        modules["common"].make_data.return_value = (
            "data.csv",
            {
                "coord_to_columns": {},
                "media_to_channel": {},
                "media_spend_to_channel": {},
            },
        )
        analysis = modules["meridian.analysis"]
        analysis.analyzer.Analyzer.side_effect = RuntimeError("init failed")
        loaded = modules[
            "meridian.schema.serde"
        ].meridian_serde.load_meridian.return_value
        rust = modules["rust_meridian.model"].model.Meridian.return_value
        with (
            patch.dict(sys.modules, {**modules, "validation": validation}),
            patch.object(sys, "argv", [str(script), "out"]),
            patch.object(sys, "path", sys.path.copy()),
            patch("os.makedirs"),
            patch("os.path.getsize", return_value=99),
            redirect_stdout(StringIO()) as output,
            self.assertLogs(validation.logger, level="ERROR") as errors,
            self.assertRaises(SystemExit) as exited,
        ):
            runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(exited.exception.code, 1)
        self.assertIn("init failed", "\n".join(errors.output))
        loaded.review.assert_called_once()
        self.assertIn("[OK]   EDA outcomes", output.getvalue())
        rust.save_json.assert_called_once()
