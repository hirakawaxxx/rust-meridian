<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="rust-meridian — Rust による高速ベイズ MMM 実装" src="docs/assets/banner-light.svg" width="100%">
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
  <a href="README.md">English</a> &nbsp;|&nbsp; <b>日本語</b>
</p>

<p align="center">
  <a href="#ベンチマーク">ベンチマーク</a> &bull;
  <a href="#アーキテクチャ">アーキテクチャ</a> &bull;
  <a href="#クイックスタート">クイックスタート</a> &bull;
  <a href="#対応機能">対応機能</a> &bull;
  <a href="#json-設定とエクスポート">JSON 設定・出力</a>
</p>

</div>

---

**`rust-meridian`** は、Google のオープンソース MMM（マーケティングミックスモデリング）フレームワーク [**Meridian**](https://github.com/google/meridian) の数理仕様・ベイズ推論（NUTS）・予算最適化を Rust で再実装したプロジェクトです。手書きの `f64` 解析勾配（adjoint）、並列 NUTS（`nuts-rs` + `rayon`）、動的計画法による予算最適化、PyO3 Python バインディング、および `wgpu`（Metal / Vulkan）バックエンドを備え、**CUDA に依存しない標準 CPU 環境で高速・省メモリに動作**します。

<table>
  <tr>
    <td width="50%">
      <h3>⚡ CPU で 4.1〜16.5 倍高速</h3>
      スレッドローカル再利用バッファを備えた手書き <code>f64</code> 解析勾配と並列 NUTS により高速化。予算最適化単体では最大 <b>149 倍</b>の高速化を達成しています。
    </td>
    <td width="50%">
      <h3>🪶 メモリ使用量を 1/48〜1/63 に削減</h3>
      4 年・300 次元超のフル機能モデルでも <b>Peak RSS 30〜43 MB</b>（公式 JAX 版は <b>1.5〜2.7 GB</b>）。最小クラスのクラウドコンテナでも余裕をもって動作します。
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>🖥️ CUDA 不要・クロスプラットフォーム</h3>
      macOS（Apple Silicon / Intel）・Linux・Windows の CPU <code>f64</code> でそのまま動作。さらに <code>wgpu</code> による Metal / Vulkan GPU バックエンドも搭載しています。
    </td>
    <td width="50%">
      <h3>🐍 Python（PyO3）&amp; CLI 両対応</h3>
      単体 CLI（<code>rust-meridian</code>）としても、GIL 解放済みの Python 拡張（<code>rust_meridian</code>）としても利用でき、Meridian 互換の JSON/CSV スキーマに対応しています。
    </td>
  </tr>
</table>

---

<a id="ベンチマーク"></a>
## ベンチマーク

実務向けの性能比較には2〜4年分の週次データを使います。Google Meridian の目安は、地域別モデルで2年以上、全国を1地域とするモデルで3年以上です。必要な期間は、データの変動や推定するパラメータ数にもよります。[Google Meridian のデータ収集ガイド](https://developers.google.com/meridian/docs/pre-modeling/collect-data#timeframe)

既定のケースは、2年分の `geo_10_2y`（10地域）と `geo_25_2y`（25地域）、3年分の `full_3y`、4年分の `full_4y` です。GitHub Actions は3年分の公式サンプル `official_geo_all` も実行します。1年分の `smoke_1y` は動作確認用で、明示的に指定して実行します。旧名の `small`、`medium`、`large` も引き続き指定できます。

以下の図と表は、旧ケース名を使った過去の計測です。`small` は現在の `smoke_1y` に当たります。計測は GitHub Actions の Linux x86_64（AMD EPYC 9V74、4論理 CPU）で行いました。[計測結果](https://github.com/hirakawaxxx/rust-meridian/actions/runs/48644268782)

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmark-light.svg">
  <img alt="rust-meridian vs 公式 google-meridian CPU・ピークメモリ比較" src="docs/assets/benchmark-light.svg" width="100%">
</picture>
</div>

> [!TIP]
> 4 年フル機能モデル（`full_4y`: 25 geo × 208 週、有料 5ch + 統制 2 + R&amp;F 2ch + Organic 1ch + プロモフラグ 2、303 次元）では、公式版が **14 分 2 秒 / 2.70 GB** かかる処理を `rust-meridian` は **2 分 38 秒 / 42.5 MB** で完了します（**速度 5.3 倍、メモリ 1/63.5、発散 0**）。

<details>
<summary><b>過去の計測結果と現在の実行コマンドを表示</b></summary>

<br/>

| Case | 構成 (G×T, dim) | Draws | Rust Total | Official Total | 速度倍率 | Rust Peak Mem | Official Peak Mem | メモリ比 | Max $\hat{R}$ | Div |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 4×52 (27d) | 4×(500+500) | 1.34s | 22.06s | **16.5x** | **29.9 MB** | 1,538.1 MB | **51.5x** | 1.0130 | 8 |
| `medium` | 10×104 (51d) | 4×(1000+1000) | 8.00s | 82.38s | **10.3x** | **35.5 MB** | 1,689.2 MB | **47.6x** | 1.0038 | 0 |
| `large` | 25×104 (104d) | 4×(1000+1000) | 12.57s | 134.22s | **10.7x** | **39.2 MB** | 1,909.1 MB | **48.8x** | 1.0128 | 4 |
| `full_3y` | 25×156 (293d, フル機能) | 4×(500+500) | 105.06s | 562.87s | **5.4x** | **40.9 MB** | 2,457.0 MB | **60.0x** | 1.0346 | 0 |
| `full_4y` | 25×208 (303d, フル機能) | 4×(500+500) | 157.65s | 841.56s | **5.3x** | **42.5 MB** | 2,697.2 MB | **63.5x** | 1.0454 | 0 |
| `official_geo_all` | 40×156 (337d, 公式 CSV) | 4×(500+500) | 100.70s | 416.07s | **4.1x** | **43.1 MB** | 2,245.9 MB | **52.1x** | 1.0326 | 8 |

- **`full_3y` / `full_4y`**: 有料 5ch + 統制 2 + R&amp;F 2ch + Organic 1ch + 非メディア施策（プロモフラグ）2。`full_3y` では全 5 チャネルの事後 ROI 平均が公式版と小数第 3 位レベルで一致しています。
- **`official_geo_all`**: Google Meridian 公式サンプル [`geo_all_channels.csv`](https://raw.githubusercontent.com/google/meridian/refs/heads/main/meridian/data/simulated_data/csv/geo_all_channels.csv)（40 geo × 156 週、有料 5ch + 統制 2 + Organic 1ch + Promo + `revenue_per_conversion`）。
- **GPU（`wgpu` Metal）ベンチマーク**: [benchmarks/metal_vs_cpu.md](benchmarks/metal_vs_cpu.md) を参照してください。

現在の実行コマンド
```bash
# ローカル（rust-meridian 単体）
cargo build --release -p meridian-py --features extension-module
python3 scripts/compare_meridian.py --suite

# ローカル（公式 google-meridian が入った仮想環境で比較）
/path/to/venv/bin/python scripts/compare_meridian.py --suite --cases geo_25_2y,full_3y,official_geo_all --with-official

# GitHub Actions（手動実行）
gh workflow run benchmark.yml
```

</details>

---

<a id="アーキテクチャ"></a>
## アーキテクチャ

```mermaid
flowchart LR
    CSV["CSV / data_config.json"] --> Data["meridian-data\n検証・前処理スケーリング"]
    Spec["ModelSpec / 事前分布"] --> Model["meridian-model\nAdstock・Hill・R&F・Knots"]
    Data --> Backend["meridian-backend\nCPU f64 解析勾配"]
    Model --> Backend
    Data -.-> GPU["meridian-gpu\nwgpu Metal / Vulkan"]
    Model -.-> GPU
    Backend --> Sampler["meridian-sampler\n並列 NUTS (nuts-rs)"]
    Sampler --> Analysis["meridian-analysis\nR-hat・ESS・ROI・DP 最適化"]
    Analysis --> Report["meridian-report\nHTML レポート"]
    Report --> CLI["meridian-cli\nrust-meridian バイナリ"]
    Analysis --> Py["meridian-py\nPyO3 Python モジュール"]
```

### ワークスペース構成（全 8 クレート）

| クレート | パス | 役割 |
| :--- | :--- | :--- |
| `meridian-data` | [`crates/meridian-data`](crates/meridian-data) | `InputData`・検証・CSV ローダー（有料メディア・統制/GQV・R&F・Organic・非メディア施策）・合成データ生成・人口/スケーリング前処理 |
| `meridian-model` | [`crates/meridian-model`](crates/meridian-model) | `ModelSpec`・8 種の事前分布（`PriorDistribution` / `PriorParam`）・幾何/二項アドストック・ヒル飽和関数・R&F 変換・時間ノット補間 |
| `meridian-backend` | [`crates/meridian-backend`](crates/meridian-backend) | `LogPosteriorBackend` トレイト・制約変換（bijector）・スレッドローカル再利用バッファ付き CPU `f64` 解析勾配 |
| `meridian-sampler` | [`crates/meridian-sampler`](crates/meridian-sampler) | `nuts-rs`（v0.19）と `rayon` による並列 NUTS 事後サンプリング・独立事前サンプリング |
| `meridian-analysis` | [`crates/meridian-analysis`](crates/meridian-analysis) | 収束診断（Split-$\hat{R}$ / Bulk ESS）・ROI/mROI/貢献度集計・DP 予算最適化・`FittedModel` JSON 保存/復元 |
| `meridian-report` | [`crates/meridian-report`](crates/meridian-report) | 学習済みモデルと予算最適化の、1 ファイルで開ける HTML レポート（適合・貢献・ROI・応答曲線・モデルの点検） |
| `meridian-cli` | [`crates/meridian-cli`](crates/meridian-cli) | バイナリ `rust-meridian`（`generate-sample` / `fit` / `analyze` / `optimize`）。`analyze` と `optimize` は `--out-html` で HTML レポートを書き出す |
| `meridian-py` | [`crates/meridian-py`](crates/meridian-py) | PyO3（`abi3-py310`）拡張モジュール `rust_meridian`（`Python::detach` による GIL 解放） |
| `meridian-gpu` | [`crates/meridian-gpu`](crates/meridian-gpu) | `wgpu`（Metal / Vulkan）による混合精度対数事後確率/勾配・応答グリッド GPU 計算 |

---

<a id="クイックスタート"></a>
## クイックスタート

### 1. PyPI からインストール（Rust 環境不要）

Linux（`x86_64` / `aarch64`）・macOS（`arm64` / `x86_64`）・Windows（`x64`）向けのビルド済み `abi3` wheel（Python 3.10+ 対応）を配布しています。

```bash
# uv で導入
uv add rust-meridian
# pandas / xarray / ArviZ 連携込みで導入
uv add "rust-meridian[all]"

# pip で導入
pip install rust-meridian
```

#### Google Meridian Drop-in 互換 API での利用例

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
> 既存の `from meridian...` スクリプトを書き換えずに動かしたい場合は、先頭で `import rust_meridian; rust_meridian.install_as_meridian()` を呼び出してください。

### 2. ソースからのビルドとテスト（Rust）

```bash
cargo test --workspace --exclude meridian-py --exclude meridian-gpu --release
```

### 3. CLI 利用例（エンドツーエンド）

```bash
# 1. 合成データ CSV と Meridian 互換の data_config.json を生成
cargo run --release --bin rust-meridian -- generate-sample \
  --out-csv /tmp/sample.csv \
  --out-data-config /tmp/data_config.json \
  --geos 4 --times 52

# 2. 並列 NUTS で学習し、モデルを JSON 保存
cargo run --release --bin rust-meridian -- fit \
  --csv /tmp/sample.csv \
  --data-config /tmp/data_config.json \
  --out-model /tmp/fitted_model.json \
  --chains 4 --warmup 500 --draws 500

# 3. 保存済みモデルから収束診断・ROI/mROI・channel_metrics.csv を出力
cargo run --release --bin rust-meridian -- analyze \
  --model /tmp/fitted_model.json \
  --out-json /tmp/report.json \
  --out-csv /tmp/channel_metrics.csv \
  --out-md /tmp/report.md

# 4. 応答グリッド事前計算と予算最適化（固定予算 / --target-roi / --target-mroi）
cargo run --release --bin rust-meridian -- optimize \
  --model /tmp/fitted_model.json \
  --step 0.02 \
  --out-json /tmp/optimization.json
```

---

<a id="対応機能"></a>
## 対応機能

- **モデル・推論**: マルチ地域 / 全国モデル、地域階層効果（`log_normal` / `normal`）、`baseline_geo`、ROI / 係数事前分布の再パラメータ化、8 種の事前分布（`Normal` / `HalfNormal` / `LogNormal` / `TruncatedNormal` / `Uniform` / `Beta` / `Gamma` / `Deterministic`）、時間ノット、幾何・二項アドストック、ヒル飽和（`hill_before_adstock`）、Reach &amp; Frequency（R&amp;F）、Organic Media、非メディア施策（プロモ・フラグ等）、ホールドアウトマスク、事前・事後サンプリング。
- **診断・最適化**: Split-$\hat{R}$、Bulk ESS、発散回数集計、ROI / mROI / 増分成果 / 貢献比率（90% 信用区間付き）、固定予算および目標 ROI / mROI 制約の DP 予算最適化。
- **設計ドキュメント**: 数理仕様・設計詳細は [docs/architecture.md](docs/architecture.md) を参照してください。

---

<a id="json-設定とエクスポート"></a>
## JSON 設定・エクスポート仕様

- `fit` は Meridian 互換の `data_config` JSON（`coord_to_columns`, `media_to_channel`, `media_spend_to_channel`, `reach_to_channel`, `frequency_to_channel`, `rf_spend_to_channel`）および `model_spec` JSON（`model_spec_kwargs`, `priors`）をそのまま読み込めます。
- `analyze` は `max_r_hat` / `max_r_hat_parameter` および 90% 信用区間の `channel_metrics.csv`（`channel,roi_mean,roi_ci_lo,roi_ci_hi,incremental_outcome_mean,pct_of_contribution_mean`）を出力します。
- `FittedModel` の JSON 保存・復元により、再学習なしで分析や別シナリオの予算最適化を繰り返し実行できます。

---

## ライセンス

[Apache License, Version 2.0](LICENSE) のもとで公開されています。本プロジェクトは Google のオープンソース [Meridian](https://github.com/google/meridian) の数理仕様を参考に独立して Rust で再実装したものであり、Google の公式プロジェクトではありません。
