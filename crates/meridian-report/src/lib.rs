//! 学習済みモデルと予算最適化の結果を、1 ファイルで開ける HTML レポートにする。
//!
//! 項目は Google Meridian の `Summarizer` / `BudgetOptimizer` / `ModelReviewer` の出力に合わせる。
//! 外部のファイルや CDN は読まない。配色と書体は CSS 変数 `--rm-*` で差し替えられる。

mod model;
mod optimization;
mod response;
mod review;

pub use model::{ModelReport, model_report};
pub use optimization::{
    Allocation, Curve, Interval, OptimizationChannel, OptimizationReport, Totals,
    optimization_report,
};

use meridian_analysis::SummaryStats;
use serde::{Deserialize, Serialize};

/// レポートの表示に要る、モデルの外の情報。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Context {
    /// 成果が売上か。`false` なら KPI の単位で表し、ROI の代わりに CPIK を出す。
    pub is_revenue: bool,
    /// ISO 4217 の通貨コード（例: `JPY`）。`None` なら金額に単位を付けない。
    pub currency: Option<String>,
    /// 見出しの横に出す項目（名前と値）。
    pub meta: Vec<(String, String)>,
}

/// 事後平均と 90% 信用区間。
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Estimate {
    pub mean: f64,
    pub median: f64,
    pub lo: f64,
    pub hi: f64,
}

impl From<SummaryStats> for Estimate {
    fn from(s: SummaryStats) -> Self {
        Estimate {
            mean: s.mean,
            median: s.median,
            lo: s.q05,
            hi: s.q95,
        }
    }
}

impl Estimate {
    fn of(samples: &[f64]) -> Self {
        SummaryStats::from_samples(samples).into()
    }
}

const CSS: &str = include_str!("assets/report.css");
const COMMON_JS: &str = include_str!("assets/common.js");

fn page(title: &str, body: &str, script: &str, data: &impl Serialize) -> String {
    // `<` を残すと、チャネル名などに含まれる `</script>` でデータの途中が切れる。
    let json = serde_json::to_string(data)
        .expect("report data has string keys only")
        .replace('<', "\\u003c");
    format!(
        r#"<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{title}</title>
<style>
{CSS}</style>
</head>
<body>
{body}
<div id="tip" role="tooltip"></div>
<script type="application/json" id="data">{json}</script>
<script>
{{
{COMMON_JS}
{script}
start();
}}
</script>
</body>
</html>
"#
    )
}

/// モデルのレポートの HTML。
pub fn render_model(report: &ModelReport) -> String {
    page(
        "マーケティング・ミックス・モデル レポート",
        include_str!("assets/model.html"),
        include_str!("assets/model.js"),
        report,
    )
}

/// 予算最適化のレポートの HTML。
pub fn render_optimization(report: &OptimizationReport) -> String {
    page(
        "予算最適化レポート",
        include_str!("assets/optimization.html"),
        include_str!("assets/optimization.js"),
        report,
    )
}
