<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="rust-meridian — High-Performance Bayesian Marketing Mix Modeling in Rust" src="docs/assets/banner-light.svg" width="100%">
</picture>

<br/>

<p align="center">
  <a href="https://pypi.org/project/rust-meridian/">
    <img src="https://img.shields.io/pypi/v/rust-meridian?color=blue&logo=pypi&logoColor=white" alt="PyPI">
  </a>
  <a href="https://github.com/hirakawaxxx/rust-meridian/actions/workflows/ci.yml">
    <img src="https://github.com/hirakawaxxx/rust-meridian/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0">
  </a>
  <img src="https://img.shields.io/badge/Rust-Edition%202024-orange?logo=rust" alt="Rust Edition 2024">
  <img src="https://img.shields.io/badge/Python-3.10%2B%20(PyO3%20abi3)-3776AB?logo=python&logoColor=white" alt="Python 3.10+ PyO3">
  <img src="https://img.shields.io/badge/GPU-wgpu%20(Metal%20%2F%20Vulkan)-06B6D4" alt="wgpu Metal Vulkan">
</p>

<p align="center">
  <b>English</b> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> &bull;
  <a href="#architecture">Architecture</a> &bull;
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#feature-coverage">Feature Coverage</a> &bull;
  <a href="#json-config-and-exports">JSON Config &amp; Exports</a>
</p>

</div>

---

**`rust-meridian`** is a clean-room Rust re-implementation of Google's open-source Bayesian Marketing Mix Modeling (MMM) framework [**Meridian**](https://github.com/google/meridian). Built from the ground up with hand-derived analytical adjoint gradients, parallel NUTS (`nuts-rs` + `rayon`), dynamic-programming budget optimization, PyO3 Python bindings, and an optional cross-platform `wgpu` backend (Metal / Vulkan), it runs fast on standard CPUs **without requiring CUDA**.

<table>
  <tr>
    <td width="50%">
      <h3>⚡ 4.1–16.5x Faster on CPU</h3>
      Hand-written <code>f64</code> analytical gradients with thread-local scratch buffers and parallel NUTS chains — up to <b>149x faster</b> on budget optimization alone.
    </td>
    <td width="50%">
      <h3>🪶 48–63x Lower Peak Memory</h3>
      Uses <b>30–43 MB Peak RSS</b> even on 4-year, 300+ dimensional full-feature models (vs. <b>1.5–2.7 GB</b> for JAX-based official Meridian). Fits comfortably in minimal cloud containers.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>🖥️ Zero CUDA Dependency</h3>
      Runs natively on macOS (Apple Silicon / Intel), Linux, and Windows in <code>f64</code> precision, plus cross-platform GPU acceleration via <code>wgpu</code> (Metal / Vulkan).
    </td>
    <td width="50%">
      <h3>🐍 Python (PyO3) &amp; CLI Ready</h3>
      Use as a standalone CLI binary (<code>rust-meridian</code>) or import directly from Python (<code>rust_meridian</code>) with full GIL release and Meridian-compatible JSON/CSV schemas.
    </td>
  </tr>
</table>

---

<a id="benchmarks"></a>
## Benchmarks

Performance benchmarks use two to four years of weekly data. Google Meridian recommends at least two years for geo-level models and three years for national models as a rule of thumb. Data needs also depend on variation and the number of parameters. [Google Meridian data collection guide](https://developers.google.com/meridian/docs/pre-modeling/collect-data#timeframe)

The default cases are `geo_10_2y` (10 geos) and `geo_25_2y` (25 geos) with two years of data, plus `full_3y` and `full_4y`. GitHub Actions also runs the three-year Google sample `official_geo_all`. Select `smoke_1y` explicitly for a quick one-year smoke test. The former names `small`, `medium`, and `large` still work as inputs.

The chart and table show an earlier run under the former case names. Its `small` case corresponds to today's `smoke_1y`. The run used GitHub Actions on Linux x86_64 (AMD EPYC 9V74, four logical CPUs). [Benchmark results](https://github.com/hirakawaxxx/rust-meridian/actions/runs/48644268782)

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmark-light.svg">
  <img alt="rust-meridian vs google-meridian CPU & Peak Memory Benchmarks" src="docs/assets/benchmark-light.svg" width="100%">
</picture>
</div>

> [!TIP]
> On the 4-year full-feature model (`full_4y`: 25 geos × 208 weeks, 5 paid media + 2 controls + 2 Reach &amp; Frequency + 1 organic media + 2 promo flags, 303 dimensions), `rust-meridian` completes end-to-end fitting, analysis, and budget optimization in **2m 38s** using **42.5 MB** RAM — compared to **14m 02s** and **2.70 GB** RAM for official `google-meridian` (**5.3x faster, 63.5x less memory, 0 divergences**).

<details>
<summary><b>View historical results and current benchmark commands</b></summary>

<br/>

| Case | Dataset (G×T, dim) | Draws | Rust Total | Official Total | Speedup | Rust Peak Mem | Official Peak Mem | Mem Ratio | Max $\hat{R}$ | Div |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 4×52 (27d) | 4×(500+500) | 1.34s | 22.06s | **16.5x** | **29.9 MB** | 1,538.1 MB | **51.5x** | 1.0130 | 8 |
| `medium` | 10×104 (51d) | 4×(1000+1000) | 8.00s | 82.38s | **10.3x** | **35.5 MB** | 1,689.2 MB | **47.6x** | 1.0038 | 0 |
| `large` | 25×104 (104d) | 4×(1000+1000) | 12.57s | 134.22s | **10.7x** | **39.2 MB** | 1,909.1 MB | **48.8x** | 1.0128 | 4 |
| `full_3y` | 25×156 (293d, full) | 4×(500+500) | 105.06s | 562.87s | **5.4x** | **40.9 MB** | 2,457.0 MB | **60.0x** | 1.0346 | 0 |
| `full_4y` | 25×208 (303d, full) | 4×(500+500) | 157.65s | 841.56s | **5.3x** | **42.5 MB** | 2,697.2 MB | **63.5x** | 1.0454 | 0 |
| `official_geo_all` | 40×156 (337d, official CSV) | 4×(500+500) | 100.70s | 416.07s | **4.1x** | **43.1 MB** | 2,245.9 MB | **52.1x** | 1.0326 | 8 |

- **`full_3y` / `full_4y`**: 5 paid media channels + 2 controls + 2 Reach &amp; Frequency channels + 1 organic media channel + 2 non-media promo flags. Posterior ROI means match official `google-meridian` to ~0.001 on `full_3y`.
- **`official_geo_all`**: Google Meridian's official [`geo_all_channels.csv`](https://raw.githubusercontent.com/google/meridian/refs/heads/main/meridian/data/simulated_data/csv/geo_all_channels.csv) (40 geos × 156 weeks, 5 media + 2 controls + 1 organic + Promo + `revenue_per_conversion`).
- **GPU (`wgpu` Metal) benchmarks**: See [benchmarks/metal_vs_cpu.md](benchmarks/metal_vs_cpu.md).

Current benchmark commands
```bash
# Local (rust-meridian only)
cargo build --release -p meridian-py --features extension-module
python3 scripts/compare_meridian.py --suite

# Local (with official google-meridian installed in venv)
/path/to/venv/bin/python scripts/compare_meridian.py --suite --cases geo_25_2y,full_3y,official_geo_all --with-official

# GitHub Actions (manual workflow_dispatch)
gh workflow run benchmark.yml
```

</details>

---

<a id="architecture"></a>
## Architecture

```mermaid
flowchart LR
    CSV["CSV / data_config.json"] --> Data["meridian-data\nValidation & Scaling"]
    Spec["ModelSpec / Priors"] --> Model["meridian-model\nAdstock, Hill, R&F, Knots"]
    Data --> Backend["meridian-backend\nCPU f64 Adjoint"]
    Model --> Backend
    Data -.-> GPU["meridian-gpu\nwgpu Metal / Vulkan"]
    Model -.-> GPU
    Backend --> Sampler["meridian-sampler\nParallel NUTS (nuts-rs)"]
    Sampler --> Analysis["meridian-analysis\nR-hat, ESS, ROI, DP Optimizer"]
    Analysis --> Report["meridian-report\nHTML reports"]
    Report --> CLI["meridian-cli\nrust-meridian binary"]
    Analysis --> Py["meridian-py\nPyO3 Python Module"]
```

### Workspace Crates

| Crate | Path | Responsibility |
| :--- | :--- | :--- |
| `meridian-data` | [`crates/meridian-data`](crates/meridian-data) | `InputData` tensors, validation, zero-dep CSV loader (paid media, controls/GQV, R&F, organic, non-media), synthetic generator, population &amp; media/KPI/control scalers |
| `meridian-model` | [`crates/meridian-model`](crates/meridian-model) | `ModelSpec`, 8 prior distributions (`PriorDistribution` / `PriorParam`), geometric &amp; binomial Adstock, Hill saturation, R&F transforms, knot basis |
| `meridian-backend` | [`crates/meridian-backend`](crates/meridian-backend) | `LogPosteriorBackend` trait, parameter bijectors, CPU `f64` analytical adjoint gradients with thread-local scratch buffers |
| `meridian-sampler` | [`crates/meridian-sampler`](crates/meridian-sampler) | Parallel NUTS posterior sampling (`nuts-rs` v0.19 + `rayon`) and independent prior predictive sampling |
| `meridian-analysis` | [`crates/meridian-analysis`](crates/meridian-analysis) | Split-$\hat{R}$ / Bulk ESS diagnostics, ROI / mROI / contribution reports, DP budget optimizer (`FixedBudget`, `FlexibleTargetRoi`, `FlexibleTargetMroi`), `FittedModel` JSON persistence |
| `meridian-report` | [`crates/meridian-report`](crates/meridian-report) | Self-contained HTML reports (Japanese) for a fitted model and an optimized budget: fit, contributions, ROI, response curves, model review |
| `meridian-cli` | [`crates/meridian-cli`](crates/meridian-cli) | `rust-meridian` CLI (`generate-sample`, `fit`, `analyze`, `optimize`); `analyze` and `optimize` write HTML reports with `--out-html` |
| `meridian-py` | [`crates/meridian-py`](crates/meridian-py) | PyO3 (`abi3-py310`) extension module `rust_meridian` with GIL release (`Python::detach`) |
| `meridian-gpu` | [`crates/meridian-gpu`](crates/meridian-gpu) | Cross-platform `wgpu` (Metal / Vulkan) mixed-precision logp/gradient &amp; response-grid acceleration |

---

<a id="quick-start"></a>
## Quick Start

### 1. Install from PyPI (No Rust toolchain required)

Pre-built `abi3` wheels are published for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`) on Python 3.10+.

```bash
# Using uv
uv add rust-meridian
# With optional pandas / xarray / ArviZ exports
uv add "rust-meridian[all]"

# Or using pip
pip install rust-meridian
```

#### Drop-in Google Meridian API

```python
from rust_meridian.data import load
from rust_meridian.model import model, spec
from rust_meridian.analysis import analyzer, optimizer

loader = load.CsvDataLoader(
    csv_path="/tmp/sample.csv",
    kpi_type="revenue",
    coord_to_columns=load.CoordToColumns(
        geo="geo",
        time="time",
        kpi="kpi",
        population="population",
        controls=["control_0"],
        media=["channel_0_imp", "channel_1_imp"],
        media_spend=["channel_0_spend", "channel_1_spend"],
    ),
    media_to_channel={"channel_0_imp": "channel_0", "channel_1_imp": "channel_1"},
    media_spend_to_channel={"channel_0_spend": "channel_0", "channel_1_spend": "channel_1"},
)
mmm = model.Meridian(input_data=loader.load(), model_spec=spec.ModelSpec(max_lag=4, knots=6))
mmm.sample_posterior(n_chains=4, n_adapt=500, n_burnin=0, n_keep=500, seed=42)

summary = analyzer.Analyzer(mmm).summary_metrics()
opt = optimizer.BudgetOptimizer(mmm).optimize(fixed_budget=True)
print("Optimal outcome:", opt.optimal_total_outcome)
```

> [!TIP]
> To run existing `google-meridian` scripts without rewriting `from meridian...` imports, call `import rust_meridian; rust_meridian.install_as_meridian()` at the top of your script.

### 2. Build &amp; Test from Source (Rust)

```bash
cargo test --workspace --exclude meridian-py --exclude meridian-gpu --release
```

### 3. End-to-End CLI Workflow

```bash
# 1. Generate synthetic CSV + Meridian-compatible data_config.json
cargo run --release --bin rust-meridian -- generate-sample \
  --out-csv /tmp/sample.csv \
  --out-data-config /tmp/data_config.json \
  --geos 4 --times 52

# 2. Fit model with 4 parallel NUTS chains and persist FittedModel JSON
cargo run --release --bin rust-meridian -- fit \
  --csv /tmp/sample.csv \
  --data-config /tmp/data_config.json \
  --out-model /tmp/fitted_model.json \
  --chains 4 --warmup 500 --draws 500

# 3. Run convergence diagnostics & channel ROI/mROI analysis
cargo run --release --bin rust-meridian -- analyze \
  --model /tmp/fitted_model.json \
  --out-json /tmp/report.json \
  --out-csv /tmp/channel_metrics.csv \
  --out-md /tmp/report.md

# 4. Precompute response grid & optimize budget (--fixed-budget / --target-roi / --target-mroi)
cargo run --release --bin rust-meridian -- optimize \
  --model /tmp/fitted_model.json \
  --step 0.02 \
  --out-json /tmp/optimization.json
```

---

<a id="feature-coverage"></a>
## Feature Coverage

- **Model &amp; Inference**: Multi-geo &amp; national models, hierarchical geo random effects (`log_normal` / `normal`), `baseline_geo`, ROI / coefficient prior reparameterization, 8 prior distributions (`Normal`, `HalfNormal`, `LogNormal`, `TruncatedNormal`, `Uniform`, `Beta`, `Gamma`, `Deterministic`), time knots, geometric &amp; binomial Adstock, Hill saturation (`hill_before_adstock`), Reach &amp; Frequency (R&amp;F), organic media, non-media treatments (promos/flags), holdout masks, prior &amp; posterior sampling.
- **Diagnostics &amp; Optimization**: Split-$\hat{R}$, Bulk ESS, divergence tracking, ROI / mROI / incremental outcome / contribution share (with 90% credible intervals), fixed-budget and flexible target-ROI / target-mROI DP budget optimizer.
- **Documentation**: Detailed mathematical &amp; architectural notes are available in [docs/architecture.md](docs/architecture.md).

---

<a id="json-config-and-exports"></a>
## JSON Config &amp; Exports

- `fit` accepts Meridian-compatible `data_config` JSON (`coord_to_columns`, `media_to_channel`, `media_spend_to_channel`, `reach_to_channel`, `frequency_to_channel`, `rf_spend_to_channel`) and `model_spec` JSON (`model_spec_kwargs`, `priors`).
- `analyze` exports `max_r_hat` / `max_r_hat_parameter` and 90% CI `channel_metrics.csv` (`channel,roi_mean,roi_ci_lo,roi_ci_hi,incremental_outcome_mean,pct_of_contribution_mean`).
- `FittedModel` JSON serialization allows re-running post-processing (analysis and budget optimization scenarios) without re-fitting.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). This project is an independent Rust re-implementation inspired by Google's open-source [Meridian](https://github.com/google/meridian) methodology and is not affiliated with or endorsed by Google.
