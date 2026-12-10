# rust-meridian

Google のオープンソース MMM（マーケティングミックスモデリング）フレームワーク **Meridian**（`google/meridian`）の数理仕様・ベイズ推論（NUTS）・予算最適化を Rust で再実装したプロジェクトです。CUDA に依存しない環境（macOS / Linux / Windows の CPU `f64`）で高速に動作します。

## ワークスペース構成

| クレート | パス | 役割 |
| :--- | :--- | :--- |
| `meridian-data` | `crates/meridian-data` | 入力データ構造（`InputData`）・検証・CSV ローダー・合成データ生成・前処理スケーリング（人口・標準化・非ゼロ中央値） |
| `meridian-model` | `crates/meridian-model` | `ModelSpec`・既定事前分布（`PriorDistribution`）・幾何/二項アドストック・ヒル飽和関数・R&F 変換・時間ノット線形補間 |
| `meridian-backend` | `crates/meridian-backend` | `LogPosteriorBackend` トレイトおよび CPU `f64` 解析勾配実装（ROI 再パラメータ化・地域階層・R&F・オーガニック・非メディア施策対応） |
| `meridian-sampler` | `crates/meridian-sampler` | `nuts-rs`（v0.19）と `rayon` による並列 NUTS サンプリング |
| `meridian-analysis` | `crates/meridian-analysis` | 収束診断（Split-$\hat{R}$ / Bulk ESS）・ROI/mROI/貢献度集計・応答グリッド予算最適化・`FittedModel` 保存/復元 |
| `meridian-cli` | `crates/meridian-cli` | バイナリ `rust-meridian`（`generate-sample` / `fit` / `analyze` / `optimize`） |
| `meridian-py` | `crates/meridian-py` | PyO3 拡張モジュール `rust_meridian`（GIL 解放・Python からの直接呼び出し・比較実験用） |

## ビルドとテスト

```bash
cargo test --workspace --exclude meridian-py --release
```

## Python バインディングと比較実験

```bash
# 1. Python 拡張モジュールをリリースビルド
cargo build --release -p meridian-py --features extension-module

# 2. rust_meridian 単体の疎通・ベンチマーク
python3 scripts/compare_meridian.py

# 3. 公式 google-meridian が入った環境（例: mmm-studio の仮想環境）で並べて比較
/path/to/venv/bin/python scripts/compare_meridian.py --with-official
```

## CLI 利用例（エンドツーエンド）

```bash
# 1. 合成データ CSV と mmm-studio 互換の data_config.json を生成
cargo run --release --bin rust-meridian -- generate-sample \
  --out-csv /tmp/sample.csv \
  --out-data-config /tmp/data_config.json \
  --geos 4 --times 40

# 2. 並列 NUTS で学習し、モデルを JSON 保存
cargo run --release --bin rust-meridian -- fit \
  --csv /tmp/sample.csv \
  --data-config /tmp/data_config.json \
  --out-model /tmp/fitted_model.json \
  --chains 4 --warmup 300 --draws 300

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

## `mmm-studio` との互換ポイント

- `fit` サブコマンドは `mmm-studio` の `data_config` JSON（`coord_to_columns`, `media_to_channel`, `media_spend_to_channel`）および `resolved_config` JSON（`model_spec_kwargs`）をそのまま読み込めます。
- `analyze` サブコマンドは `max_r_hat` / `max_r_hat_parameter` および 90% 信用区間の `channel_metrics.csv`（`channel,roi_mean,roi_ci_lo,roi_ci_hi,incremental_outcome_mean,pct_of_contribution_mean`）を出力します。
- `FittedModel` の保存・復元により、学習済みモデルに対する後処理（診断・集計・最適化）のみの再実行に対応します。
