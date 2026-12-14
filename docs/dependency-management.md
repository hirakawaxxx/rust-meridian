# Dependency management (Rust, GitHub Actions, benchmark Python)

## Rust / Cargo

- `Cargo.lock` is committed. CI runs Cargo with **`--locked`** so lockfile drift fails the build.
- **Routine updates:** merge Dependabot `cargo` PRs after CI is green.
- **Manual or indirect dependency changes** (editing `Cargo.toml`, `cargo add`, or a transitive you intend to change):
  1. Run `cargo update -p <crate>` (or `cargo update` for a full refresh) locally.
  2. Run `cargo test --locked --workspace --exclude meridian-py --exclude meridian-gpu --release` and clippy/fmt as in CI.
  3. Inspect the `Cargo.lock` diff; note why each version changed.
  4. Commit `Cargo.toml` / `Cargo.lock` together.

`cargo audit` is run in CI against the committed lockfile; address advisories via `cargo update` or dependency upgrades.

## GitHub Actions

- Workflow steps pin third-party actions to a **full commit SHA**, with the **release tag in an end-of-line comment** (for example `# v7`).
- **Routine updates:** merge Dependabot `github-actions` PRs; they should update both SHA and comment.
- **Manual action bump:** resolve the tag on the action’s official repository (`…/releases` or `git/ref/tags/<tag>`), set `uses: owner/repo@<40-char-sha> # <tag>`, and run `python -m unittest python.tests.test_workflow_hardening -v`.

## Benchmark Python (unpublished wheel extras)

The core `pyproject.toml` optional extras stay unconstrained for library consumers. **CI benchmark** installs a pinned comparison stack from:

- `.github/requirements/benchmark.txt`

Benchmark workflow: `uv pip install -r .github/requirements/benchmark.txt`.

**Routine updates:** Dependabot `pip` on `/.github/requirements` (7-day cooldown). **Ad hoc:** edit the constraints file, run the benchmark workflow or local `compare_meridian.py --with-official`, then commit.

## Dependabot cooldown

| Ecosystem        | Normal version updates | Security updates      |
|-----------------|------------------------|------------------------|
| `cargo`         | 7-day cooldown         | no cooldown (GitHub default) |
| `github-actions`| 7-day cooldown         | no cooldown            |
| `pip` (benchmark)| 7-day cooldown        | no cooldown            |

Security update PRs from Dependabot are not delayed by `cooldown`.