# 本家 Meridian 形式（MmmKernel proto）互換の検証メモ

検証日: 2026-12-11 / google-meridian 2.2.2（`[schema]` extra、mmm-proto-schema 1.8.0、JAX backend）/ rust-meridian 0.1.0（main @ d2fb339）

## 結論

rust-meridian で学習した事後サンプルを本家の `InferenceData` 形式に詰め直すと、本家の `save_meridian` / `load_meridian` でそのまま往復でき、本家の後処理が全部動いた。パラメータの定義とスケールは本家と一致している。

- 本家 Analyzer に rust の draws を渡した ROI・incremental outcome は、rust 自身の Analyzer と小数 4 桁まで一致（02）。
- 本家 `predictive_accuracy` の R² は geo 0.999 / national 0.985（合成データ）で、mu_t・tau_g・gamma_gc・beta_gm のスケールが本家と一致していることも確かめた。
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

## 方式

`common.rust_to_official()`: 同じデータ・仕様で本家 `Meridian` を（学習せずに）作り、rust の制約パラメータを `posterior` / `prior` グループの xarray に組み直して `_inference_data` に注入する。本家に足りない派生変数 `mu_t` は `knot_info.weights @ knot_values` で計算。`beta_gm`・`gamma_gc` は rust の `posterior_draws_json` に既に入っている。

## 制約・未確認

- 対象は paid media + controls の geo モデルだけ。R&F、organic、non-media、national、`unique_sigma_for_each_geo`、カスタム prior は未確認。rust と本家で同じ prior にする対応表が要る。
- `sample_stats` / `trace` グループは空（rust がドローごとの統計を保存していないため）。review の収束判定は posterior からの R-hat で動いた。
- 書き出しに本家 Meridian（JAX・TFP）が要る。後処理も本家なので、その部分のメモリと時間は本家と同じ。
- private 属性 `_inference_data` を書き換えている。本家の版が上がると壊れうる。

## 実行

```bash
pip install "google-meridian[schema]==2.2.2" && maturin develop --release
python scripts/serde_spike/01_inventory.py /tmp/spike/off   # 本家で学習して中身を棚卸し
python scripts/serde_spike/02_rust_to_official.py /tmp/spike/r2o  # 注入・保存・ROI 比較
python scripts/serde_spike/03_downstream.py /tmp/spike/ds   # 本家の後処理を一通り実行
```
