#!/usr/bin/env python3
"""Dependabot PR をメタデータのみでトリアージし、GitHub Actions Job Summary 用 Markdown を生成する。

リポジトリに明示的な Dependabot 運用方針が無い場合のデフォルト:
- semver-major / semver-minor / security → 要レビュー
- semver-patch → 要確認（自動マージ対象とはしない）
- unknown → 要確認
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass

DEPENDABOT_LOGIN = "dependabot[bot]"

REVIEW_REQUIRED = "要レビュー"
REVIEW_CONFIRM = "要確認"

_BUMP_TITLE = re.compile(
    r"^(?:[\w-]+(?:\([^)]*\))?!?:\s*)?bump\s+"
    r"(?P<name>\S+)\s+from\s+(?P<from_ver>\S+)\s+to\s+(?P<to_ver>\S+)"
    r"(?:\s+in\s+/\S+)?$",
    re.IGNORECASE,
)

_HEX_SHA = re.compile(r"^[0-9a-f]{7,40}$", re.IGNORECASE)

_LABEL_TO_UPDATE = {
    "major-version": "semver-major",
    "minor-version": "semver-minor",
    "patch-version": "semver-patch",
    "security": "security",
}

_UPDATE_SEVERITY = {
    "unknown": 0,
    "semver-patch": 1,
    "semver-minor": 2,
    "semver-major": 3,
    "security": 4,
}


@dataclass(frozen=True)
class PullRequestInfo:
    user_login: str = ""
    title: str = ""
    body: str = ""
    labels: tuple[str, ...] = ()
    number: int | None = None

    def label_names(self) -> tuple[str, ...]:
        return self.labels


@dataclass(frozen=True)
class TriageResult:
    dependency_name: str | None
    ecosystem: str
    update_type: str
    review: str
    pr_number: int | None
    title: str

    @property
    def update_type_display(self) -> str:
        mapping = {
            "semver-major": "semver-major（メジャー）",
            "semver-minor": "semver-minor（マイナー）",
            "semver-patch": "semver-patch（パッチ）",
            "security": "security（セキュリティ）",
            "unknown": "unknown（不明）",
        }
        return mapping.get(self.update_type, self.update_type)


def is_dependabot_pr(info: PullRequestInfo) -> bool:
    return info.user_login == DEPENDABOT_LOGIN


def _match_bump(title: str) -> re.Match[str] | None:
    return _BUMP_TITLE.match(title.strip())


def _is_github_actions_label(labels: set[str]) -> bool:
    return "github-actions" in labels or "github_actions" in labels


def infer_ecosystem(info: PullRequestInfo) -> str:
    labels = {name.lower() for name in info.label_names()}
    if _is_github_actions_label(labels):
        return "github-actions"
    if "rust" in labels or "cargo" in labels:
        return "cargo"

    match = _match_bump(info.title or "")
    if match:
        name = match.group("name")
        if name.startswith("actions/") or "/" in name:
            return "github-actions"
        return "cargo"
    return "unknown"


def _parse_semver_tuple(version: str) -> tuple[int, ...] | None:
    v = version.strip().lstrip("vV")
    if _HEX_SHA.fullmatch(v):
        return None
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?", v)
    if not m:
        return None
    parts = [int(m.group(i) or 0) for i in range(1, 4)]
    return tuple(parts)


def _semver_delta(from_ver: str, to_ver: str) -> str | None:
    a = _parse_semver_tuple(from_ver)
    b = _parse_semver_tuple(to_ver)
    if a is None or b is None:
        return None
    length = max(len(a), len(b))
    a_pad = a + (0,) * (length - len(a))
    b_pad = b + (0,) * (length - len(b))
    if b_pad < a_pad:
        return "unknown"
    if b_pad == a_pad:
        return "unknown"
    if b_pad[0] > a_pad[0]:
        return "semver-major"
    if length > 1 and b_pad[1] > a_pad[1]:
        return "semver-minor"
    if length > 2 and b_pad[2] > a_pad[2]:
        return "semver-patch"
    return "unknown"


def _strictest_update_type(*candidates: str) -> str:
    if not candidates:
        return "unknown"
    return max(candidates, key=lambda t: _UPDATE_SEVERITY.get(t, 0))


def _update_types_from_labels(info: PullRequestInfo) -> list[str]:
    found: list[str] = []
    for label in info.label_names():
        key = label.lower()
        if key in _LABEL_TO_UPDATE:
            found.append(_LABEL_TO_UPDATE[key])
    return found


def _security_from_body(body: str) -> str | None:
    lowered = body.lower()
    if "security updates" in lowered or "security update" in lowered:
        return "security"
    return None


def classify_update_type(info: PullRequestInfo) -> str:
    candidates: list[str] = []
    candidates.extend(_update_types_from_labels(info))

    security = _security_from_body(info.body or "")
    if security:
        candidates.append(security)

    match = _match_bump(info.title or "")
    if match:
        delta = _semver_delta(match.group("from_ver"), match.group("to_ver"))
        if delta:
            candidates.append(delta)

    return _strictest_update_type(*candidates)


def decide_review(update_type: str, ecosystem: str) -> str:
    """既存の明示方針が無いため、更新種別ベースの conservative なデフォルト。"""
    del ecosystem
    if update_type in ("semver-major", "semver-minor", "security"):
        return REVIEW_REQUIRED
    return REVIEW_CONFIRM


def _dependency_from_title(title: str) -> str | None:
    match = _match_bump(title)
    if match:
        return match.group("name")
    return None


def triage(info: PullRequestInfo) -> TriageResult:
    ecosystem = infer_ecosystem(info)
    update_type = classify_update_type(info)
    review = decide_review(update_type, ecosystem)
    return TriageResult(
        dependency_name=_dependency_from_title(info.title or ""),
        ecosystem=ecosystem,
        update_type=update_type,
        review=review,
        pr_number=info.number,
        title=info.title or "",
    )


def _escape_table_cell(value: str) -> str:
    single_line = " ".join(value.split())
    return single_line.replace("|", "\\|").replace("`", "")


def format_job_summary(result: TriageResult) -> str:
    safe_title = _escape_table_cell(result.title)
    lines = [
        "## Dependabot PR トリアージ",
        "",
        "| 項目 | 値 |",
        "| --- | --- |",
        f"| PR | #{result.pr_number or '—'} {safe_title} |",
        f"| パッケージ / エコシステム | {result.dependency_name or '—'} / `{result.ecosystem}` |",
        f"| **更新種別** | `{result.update_type_display}` |",
        f"| **要レビュー判定** | **{result.review}** |",
        "",
        "### 補足",
        "",
        "- このジョブは PR の依存コードをビルド・実行しません（メタデータのみ参照）。",
        "- 自動承認・マージ・外部への書き込みは行いません。",
        "- リポジトリに Dependabot 運用方針が未定義のため、上記は conservative なデフォルトです。",
        "- セキュリティ更新は本文キーワードまたは `security` ラベルが無い場合、検出できないことがあります。",
    ]
    if result.update_type == "unknown":
        lines.append("- 更新種別が不明なため、**要確認** としています。")
    return "\n".join(lines) + "\n"


def _load_pr_info_from_env() -> PullRequestInfo:
    raw_labels = os.environ.get("PR_LABELS", "[]")
    try:
        parsed = json.loads(raw_labels)
        if not isinstance(parsed, list):
            labels: tuple[str, ...] = ()
        else:
            labels = tuple(str(x) for x in parsed)
    except json.JSONDecodeError:
        labels = ()

    number_raw = os.environ.get("PR_NUMBER", "")
    number = int(number_raw) if number_raw.isdigit() else None

    return PullRequestInfo(
        user_login=os.environ.get("PR_USER_LOGIN", ""),
        title=os.environ.get("PR_TITLE", ""),
        body=os.environ.get("PR_BODY", ""),
        labels=labels,
        number=number,
    )


def _parse_pr_payload(payload: object) -> PullRequestInfo:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    labels_raw = payload.get("labels", [])
    labels: tuple[str, ...]
    if isinstance(labels_raw, list):
        labels = tuple(str(x) for x in labels_raw)
    else:
        labels = ()
    number = payload.get("number")
    pr_number = number if isinstance(number, int) else None
    return PullRequestInfo(
        user_login=str(payload.get("user_login", "")),
        title=str(payload.get("title", "")),
        body=str(payload.get("body", "")),
        labels=labels,
        number=pr_number,
    )


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]

    if args and args[0] in ("-h", "--help"):
        print("Usage: dependabot_triage.py [pr-json]", file=sys.stderr)
        return 0

    if args:
        try:
            info = _parse_pr_payload(json.loads(args[0]))
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"Invalid input: {exc}", file=sys.stderr)
            return 2
    else:
        info = _load_pr_info_from_env()

    if not is_dependabot_pr(info):
        print("Not a Dependabot PR; skipping triage.", file=sys.stderr)
        return 0

    summary = format_job_summary(triage(info))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())