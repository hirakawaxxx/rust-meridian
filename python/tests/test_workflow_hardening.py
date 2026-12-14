"""CI workflow policy checks (action pinning, permissions, cargo --locked)."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
DEPENDABOT = REPO_ROOT / ".github" / "dependabot.yml"

USES_LINE = re.compile(
    r"^(?P<indent>\s*)-?\s*uses:\s*(?P<ref>[^\s#]+)(?:\s*#\s*(?P<version>.+))?\s*$",
    re.MULTILINE,
)
FULL_SHA_REF = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")


class WorkflowHardeningTests(unittest.TestCase):
    def _read(self, name: str) -> str:
        return (WORKFLOWS / name).read_text(encoding="utf-8")

    def test_external_actions_pinned_to_full_sha_with_version_comment(self) -> None:
        for workflow_path in sorted(WORKFLOWS.glob("*.yml")):
            text = workflow_path.read_text(encoding="utf-8")
            for match in USES_LINE.finditer(text):
                ref = match.group("ref")
                version_comment = (match.group("version") or "").strip()
                self.assertRegex(
                    ref,
                    FULL_SHA_REF,
                    msg=f"{workflow_path.name}: unpinned action {ref!r}",
                )
                self.assertTrue(
                    version_comment,
                    msg=f"{workflow_path.name}: missing version comment for {ref!r}",
                )

    def test_ci_workflow_permissions_and_cargo_locked(self) -> None:
        text = self._read("ci.yml")
        self.assertIn("permissions:\n  contents: read", text)
        self.assertNotIn("permissions:\n  contents: write", text)
        self.assertIn("cargo test --locked", text)
        self.assertIn("cargo clippy --locked", text)
        self.assertIn("cargo build --locked", text)
        self.assertIn("run: cargo audit", text)
        self.assertNotIn("cargo audit --locked", text)

    def test_benchmark_workflow_permissions(self) -> None:
        text = self._read("benchmark.yml")
        self.assertIn("permissions:\n  contents: read", text)
        self.assertNotIn("actions:", text)
        self.assertIn("cargo build --locked", text)

    def test_workflows_do_not_grant_actions_token_scope(self) -> None:
        """upload/download-artifact v4 do not require GITHUB_TOKEN actions: read/write."""
        for name in ("ci.yml", "benchmark.yml", "release.yml"):
            text = self._read(name)
            self.assertNotIn(
                "actions: write",
                text,
                msg=f"{name} must not grant actions: write",
            )
            self.assertNotIn(
                "actions: read",
                text,
                msg=f"{name} must not grant actions: read",
            )

    def test_release_workflow_separates_publish_permissions(self) -> None:
        text = self._read("release.yml")
        self.assertIn("permissions:\n  contents: read", text)
        self.assertRegex(
            text,
            r"github-release:[\s\S]*?permissions:\s*\n\s*contents: write",
        )
        self.assertRegex(
            text,
            r"publish-testpypi:[\s\S]*?permissions:\s*\n\s*id-token: write",
        )
        self.assertRegex(
            text,
            r"publish-pypi:[\s\S]*?permissions:\s*\n\s*id-token: write",
        )
        self.assertNotRegex(
            text,
            r"publish-pypi:[\s\S]*?permissions:[\s\S]*?contents: write",
        )
        self.assertIn("--locked", text)

    def test_dependabot_cooldown_and_pip_constraints(self) -> None:
        text = DEPENDABOT.read_text(encoding="utf-8")
        self.assertGreaterEqual(text.count("default-days: 7"), 3)
        self.assertIn('directory: "/.github/requirements"', text)
        constraints = REPO_ROOT / ".github" / "requirements" / "benchmark.txt"
        self.assertTrue(constraints.is_file(), msg="benchmark requirements file missing")


if __name__ == "__main__":
    unittest.main()