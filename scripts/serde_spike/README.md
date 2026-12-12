# 本家 Meridian 形式（MmmKernel proto）互換の検証メモ

検証日: 2026-12-11 / google-meridian 2.2.2（`[schema]` extra、mmm-proto-schema 1.8.0、JAX backend）/ rust-meridian 0.1.0（main @ d2fb339）

## 結論

今回の合成データでは、rust-meridian で学習した事後サンプルを本家の `InferenceData` 形式に詰め直すと、本家の `save_meridian` / `load_meridian` で往復でき、下記の後処理を実行できた。

- 同じ draws で本家 Analyzer と rust の Analyzer を比較したところ、2 チャネルとも ROI と incremental outcome（増分効果）の事後平均が下記の許容誤差内に収まった（02）。
- 本家 `predictive_accuracy` の R² は geo 0.999 / national 0.985（合成データ）。これは予測の当てはまりであり、個々のパラメータの一致を保証するものではない。
- 本家の後処理（03、5 geo × 104 週、3 media、2 controls、4×500 draws、prior 500）:

| 処理 | 結果 | 時間 |
| --- | --- | --- |
| `Meridian.review()`（ModelReviewer 8 チェック） | OK、health_score 99.99、ImplausibleROI のみ REVIEW | 3.3s |
| `Summarizer.output_model_results_summary`（report.html） | OK、420 KB | 10.9s |
| `BudgetOptimizer.optimize(fixed_budget=True)` | OK | 8.6s |
| `summary_metrics(include_prior=True, confidence_level=0.8)` | OK | 0.7s |
| `response_curves` / `expected_vs_actual_data` / `baseline_summary_metrics` / `negative_baseline_probability` / `rhat_summary` | OK | 各 0.4s 以下 |
| EDA（`eda_outcomes`、データだけのチェック） | OK | 0.9s |

- ファイルサイズ: rust の JSON 9.9 MB に対し binpb 5.4 MB（prior 込み）。

## 判定基準

- `02_rust_to_official.py`: 表示用に丸める前の平均値を `math.isclose(rel_tol=1e-5, abs_tol=1e-6)` で比較する。値の大きさに応じた相対誤差と、ゼロ付近での絶対誤差のうち大きい方までを許容する。どちらかの値が非有限、または許容誤差を超えた場合は、チャネル・指標・両方の値を示して非ゼロで終了する。ROI の信用区間と R² は表示のみ。
- `03_downstream.py`: 10 項目の後処理のうち例外が発生した項目を `[FAIL]` として記録し、残りの処理も実行する。サイズ比較を出力後、全項目成功なら終了コード `0`、1 件でも失敗すれば `1` を返す。`Meridian.review()` が返す `REVIEW` などの診断結果は、処理自体の失敗には含めない。

## 方式

`common.rust_to_official()`: 同じデータ・仕様で本家 `Meridian` を（学習せずに）作り、rust の制約パラメータを `posterior` / `prior` グループの xarray に組み直して `_inference_data` に注入する。本家に足りない派生変数 `mu_t` は `knot_info.weights @ knot_values` で計算。`beta_gm`・`gamma_gc` は rust の `posterior_draws_json` に既に入っている。

## 制約・未確認

- 対象は paid media + controls の geo モデルだけ。R&F、organic、non-media、national、`unique_sigma_for_each_geo`、カスタム prior は未確認。rust と本家で同じ prior にする対応表が要る。
- `sample_stats` / `trace` グループは空（rust がドローごとの統計を保存していないため）。review の収束判定は posterior からの R-hat で動いた。
- 書き出しに本家 Meridian（JAX・TFP）が要る。後処理も本家なので、その部分のメモリと時間は本家と同じ。
- private 属性 `_inference_data` を書き換えている。本家の版が上がると壊れうる。

## 実行

```bash
# リポジトリのルートから実行。判定ロジックのテストは標準ライブラリだけで実行できる。
uv run --no-project python -m unittest discover -s python/tests -p test_serde_spike.py -v

# 本家との比較には Rust 2024 対応のツールチェーンが必要。
uv venv --python 3.12
source .venv/bin/activate
uv pip install . "google-meridian[schema]==2.2.2" "mmm-proto-schema==1.8.0"
uv run --no-project scripts/serde_spike/01_inventory.py .cursor/tmp/spike/off   # 本家で学習して中身を棚卸し
uv run --no-project scripts/serde_spike/02_rust_to_official.py .cursor/tmp/spike/r2o  # 注入・保存・平均値の比較
uv run --no-project scripts/serde_spike/03_downstream.py .cursor/tmp/spike/ds   # 本家の後処理を一通り実行
```
