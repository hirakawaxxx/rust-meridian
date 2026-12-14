"""Dependabot PR トリアージロジックのテスト。"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from dependabot_triage import (  # noqa: E402
    REVIEW_CONFIRM,
    REVIEW_REQUIRED,
    PullRequestInfo,
    classify_update_type,
    decide_review,
    format_job_summary,
    infer_ecosystem,
    is_dependabot_pr,
    main,
    triage,
)


class TestDependabotDetection(unittest.TestCase):
    def test_dependabot_user(self) -> None:
        self.assertTrue(is_dependabot_pr(PullRequestInfo(user_login="dependabot[bot]")))

    def test_other_user(self) -> None:
        self.assertFalse(is_dependabot_pr(PullRequestInfo(user_login="alice")))


class TestEcosystem(unittest.TestCase):
    def test_github_actions_label_hyphen(self) -> None:
        info = PullRequestInfo(labels=["dependencies", "github-actions"])
        self.assertEqual(infer_ecosystem(info), "github-actions")

    def test_github_actions_label_underscore(self) -> None:
        info = PullRequestInfo(labels=["dependencies", "github_actions"])
        self.assertEqual(infer_ecosystem(info), "github-actions")

    def test_cargo_label(self) -> None:
        info = PullRequestInfo(labels=["dependencies", "rust"])
        self.assertEqual(infer_ecosystem(info), "cargo")

    def test_title_heuristic_actions(self) -> None:
        info = PullRequestInfo(title="Bump actions/checkout from v4 to v5")
        self.assertEqual(infer_ecosystem(info), "github-actions")

    def test_third_party_action_slash_in_name(self) -> None:
        info = PullRequestInfo(
            title="build(deps): bump dtolnay/rust-toolchain from 1.89.0 to 1.90.0"
        )
        self.assertEqual(infer_ecosystem(info), "github-actions")

    def test_title_heuristic_cargo(self) -> None:
        info = PullRequestInfo(title="Bump serde from 1.0.1 to 1.0.2")
        self.assertEqual(infer_ecosystem(info), "cargo")

    def test_unknown_ecosystem(self) -> None:
        info = PullRequestInfo(title="chore: something")
        self.assertEqual(infer_ecosystem(info), "unknown")


class TestRealDependabotRegression(unittest.TestCase):
    """hirakawaxxx/rust-meridian の実 Dependabot PR タイトルに基づく回帰。"""

    def test_pr21_pyo3_minor(self) -> None:
        info = PullRequestInfo(
            user_login="dependabot[bot]",
            title="build(deps): bump pyo3 from 0.29.3 to 0.30.1",
            labels=["dependencies", "rust"],
            number=21,
        )
        result = triage(info)
        self.assertEqual(result.dependency_name, "pyo3")
        self.assertEqual(result.ecosystem, "cargo")
        self.assertEqual(result.update_type, "semver-minor")
        self.assertEqual(result.review, REVIEW_REQUIRED)

    def test_pr20_pollster_major(self) -> None:
        info = PullRequestInfo(
            user_login="dependabot[bot]",
            title="build(deps): bump pollster from 0.4.0 to 1.0.3",
            labels=["dependencies", "rust"],
            number=20,
        )
        result = triage(info)
        self.assertEqual(result.dependency_name, "pollster")
        self.assertEqual(result.update_type, "semver-major")
        self.assertEqual(result.review, REVIEW_REQUIRED)

    def test_pr19_wgpu_major(self) -> None:
        info = PullRequestInfo(
            user_login="dependabot[bot]",
            title="chore(deps): bump wgpu from 24.0.5 to 31.0.1",
            labels=["dependencies", "rust"],
            number=19,
        )
        result = triage(info)
        self.assertEqual(result.dependency_name, "wgpu")
        self.assertEqual(result.update_type, "semver-major")
        self.assertEqual(result.review, REVIEW_REQUIRED)

    def test_pr18_checkout_major(self) -> None:
        info = PullRequestInfo(
            user_login="dependabot[bot]",
            title="build(deps): bump actions/checkout from 4 to 7",
            labels=["dependencies", "github_actions"],
            number=18,
        )
        result = triage(info)
        self.assertEqual(result.dependency_name, "actions/checkout")
        self.assertEqual(result.ecosystem, "github-actions")
        self.assertEqual(result.update_type, "semver-major")
        self.assertEqual(result.review, REVIEW_REQUIRED)


class TestUpdateType(unittest.TestCase):
    def test_label_major(self) -> None:
        info = PullRequestInfo(labels=["major-version", "dependencies"])
        self.assertEqual(classify_update_type(info), "semver-major")

    def test_label_security(self) -> None:
        info = PullRequestInfo(labels=["security", "dependencies"])
        self.assertEqual(classify_update_type(info), "security")

    def test_title_patch(self) -> None:
        info = PullRequestInfo(title="Bump serde from 1.0.1 to 1.0.2")
        self.assertEqual(classify_update_type(info), "semver-patch")

    def test_title_minor(self) -> None:
        info = PullRequestInfo(title="Bump serde from 1.0.1 to 1.1.0")
        self.assertEqual(classify_update_type(info), "semver-minor")

    def test_title_major(self) -> None:
        info = PullRequestInfo(title="Bump serde from 1.0.1 to 2.0.0")
        self.assertEqual(classify_update_type(info), "semver-major")

    def test_actions_tag_bump(self) -> None:
        info = PullRequestInfo(
            title="Bump actions/checkout from v4 to v5",
            labels=["github-actions"],
        )
        self.assertEqual(classify_update_type(info), "semver-major")

    def test_unknown(self) -> None:
        info = PullRequestInfo(title="Update dependencies")
        self.assertEqual(classify_update_type(info), "unknown")

    def test_label_patch_title_major_uses_stricter(self) -> None:
        info = PullRequestInfo(
            title="build(deps): bump serde from 1.0.0 to 2.0.0",
            labels=["patch-version"],
        )
        self.assertEqual(classify_update_type(info), "semver-major")

    def test_body_security_with_parsed_title(self) -> None:
        info = PullRequestInfo(
            title="build(deps): bump serde from 1.0.0 to 1.0.1",
            body="Bumps serde to address security update in transitive dependency.",
        )
        self.assertEqual(classify_update_type(info), "security")

    def test_downgrade_unknown(self) -> None:
        info = PullRequestInfo(title="Bump serde from 2.0.0 to 1.9.0")
        self.assertEqual(classify_update_type(info), "unknown")


class TestReviewDecision(unittest.TestCase):
    def test_major_requires_review(self) -> None:
        self.assertEqual(decide_review("semver-major", "cargo"), REVIEW_REQUIRED)

    def test_security_requires_review(self) -> None:
        self.assertEqual(decide_review("security", "cargo"), REVIEW_REQUIRED)

    def test_minor_requires_review(self) -> None:
        self.assertEqual(decide_review("semver-minor", "cargo"), REVIEW_REQUIRED)

    def test_patch_needs_confirm(self) -> None:
        self.assertEqual(decide_review("semver-patch", "cargo"), REVIEW_CONFIRM)

    def test_unknown_needs_confirm(self) -> None:
        self.assertEqual(decide_review("unknown", "github-actions"), REVIEW_CONFIRM)


class TestTriageIntegration(unittest.TestCase):
    def test_full_triage_result(self) -> None:
        info = PullRequestInfo(
            user_login="dependabot[bot]",
            title="Bump serde from 1.0.1 to 1.0.2",
            labels=["dependencies", "rust"],
            number=42,
        )
        result = triage(info)
        self.assertEqual(result.ecosystem, "cargo")
        self.assertEqual(result.update_type, "semver-patch")
        self.assertEqual(result.review, REVIEW_CONFIRM)
        self.assertEqual(result.dependency_name, "serde")

    def test_job_summary_review_judgment(self) -> None:
        info = PullRequestInfo(
            user_login="dependabot[bot]",
            title="Bump tokio from 1.40.0 to 1.41.0",
            labels=["dependencies", "rust", "minor-version"],
            number=7,
        )
        summary = format_job_summary(triage(info))
        self.assertIn("更新種別", summary)
        self.assertIn("要レビュー判定", summary)
        self.assertIn(f"**{REVIEW_REQUIRED}**", summary)

    def test_unknown_summary_note(self) -> None:
        info = PullRequestInfo(
            user_login="dependabot[bot]",
            title="Update dependencies",
            number=99,
        )
        summary = format_job_summary(triage(info))
        self.assertIn("不明なため", summary)


class TestCliAndEnv(unittest.TestCase):
    def test_cli_json_roundtrip(self) -> None:
        payload = {
            "user_login": "dependabot[bot]",
            "title": "Bump serde from 1.0.0 to 1.0.1",
            "body": "",
            "labels": ["dependencies", "rust"],
            "number": 1,
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([json.dumps(payload)])
        self.assertEqual(code, 0)
        self.assertIn("更新種別", buf.getvalue())

    def test_non_dependabot_skips(self) -> None:
        payload = {"user_login": "alice", "title": "Bump x", "labels": []}
        err = io.StringIO()
        out = io.StringIO()
        with redirect_stderr(err), redirect_stdout(out):
            code = main([json.dumps(payload)])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("skipping", err.getvalue())

    def test_help(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["--help"])
        self.assertEqual(code, 0)

    def test_env_loader(self) -> None:
        env = {
            "PR_USER_LOGIN": "dependabot[bot]",
            "PR_TITLE": "build(deps): bump serde from 1.0.0 to 1.0.1",
            "PR_BODY": "",
            "PR_NUMBER": "5",
            "PR_LABELS": '["rust","dependencies"]',
        }
        old = os.environ.copy()
        try:
            os.environ.clear()
            os.environ.update(env)
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main([])
            self.assertEqual(code, 0)
            self.assertIn("serde", buf.getvalue())
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_invalid_json_exits_2(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["{not-json"])
        self.assertEqual(code, 2)

    def test_env_invalid_labels_json(self) -> None:
        env = {
            "PR_USER_LOGIN": "dependabot[bot]",
            "PR_TITLE": "Bump serde from 1.0.0 to 1.0.1",
            "PR_LABELS": "not-json",
        }
        old = os.environ.copy()
        try:
            os.environ.clear()
            os.environ.update(env)
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main([])
            self.assertEqual(code, 0)
        finally:
            os.environ.clear()
            os.environ.update(old)


if __name__ == "__main__":
    unittest.main()