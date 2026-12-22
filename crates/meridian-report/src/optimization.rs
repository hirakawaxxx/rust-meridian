//! 予算最適化のレポートのデータ。

use meridian_analysis::{AnalysisError, BudgetScenario, OptimizationResult};
use meridian_backend::ConstrainedParams;
use meridian_data::InputData;
use meridian_model::ModelSpec;
use serde::{Deserialize, Serialize};

use crate::response::Response;
use crate::{Context, Estimate};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Interval {
    pub mean: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

/// 1 チャネルの、最適化の前か後の状態。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Allocation {
    pub spend: f64,
    pub share: f64,
    pub roi: Option<f64>,
    pub mroi: Option<f64>,
    pub incremental_outcome: Interval,
}

/// 費用に対する増分成果（事後平均と 90% 信用区間）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Curve {
    pub spend: Vec<f64>,
    pub mean: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
}

impl Curve {
    /// 1 点を足す。`samples` はその費用での事後サンプル。
    pub fn push(&mut self, spend: f64, samples: &[f64]) {
        let e = Estimate::of(samples);
        self.spend.push(spend);
        self.mean.push(e.mean);
        self.lo.push(e.lo);
        self.hi.push(e.hi);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationChannel {
    pub channel: String,
    pub planned: Allocation,
    pub optimized: Allocation,
    pub spend_lower: f64,
    pub spend_upper: f64,
    /// 空なら応答曲線を描かない。
    #[serde(default)]
    pub curve: Curve,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Totals {
    pub spend: f64,
    pub roi: Option<f64>,
    pub incremental_outcome: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationReport {
    #[serde(default)]
    pub context: Context,
    pub start_date: String,
    pub end_date: String,
    pub target_roi: Option<f64>,
    pub target_mroi: Option<f64>,
    pub n_chains: usize,
    pub n_draws: usize,
    pub channels: Vec<OptimizationChannel>,
    pub planned: Totals,
    pub optimized: Totals,
    pub warnings: Vec<String>,
}

/// 応答曲線を評価する倍率。0 の近くは曲がりが急なので細かくする。
pub(crate) const CURVE: [f64; 13] = [
    0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0,
];
/// 限界 ROI を求めるときの費用の増分（Meridian と同じ +1%）。
const MARGINAL_STEP: f64 = 0.01;

/// `optimize_budget` の結果（全期間・グリッドの倍率 `bounds` の範囲）からレポートのデータを作る。
#[allow(clippy::too_many_arguments)]
pub fn optimization_report(
    input: &InputData,
    spec: &ModelSpec,
    chains: &[Vec<ConstrainedParams>],
    population_scaled_controls: Option<&[bool]>,
    result: &OptimizationResult,
    bounds: (f64, f64),
    context: Context,
) -> Result<OptimizationReport, AnalysisError> {
    let resp = Response::new(input, spec, chains, population_scaled_controls)?;
    let side = |samples: &[Vec<f64>], spend: f64, total: f64| {
        let e = Estimate::of(&samples[0]);
        let bumped = Estimate::of(&samples[1]).mean;
        let per_spend = |x: f64, s: f64| (s > 0.0).then(|| x / s);
        Allocation {
            spend,
            share: if total > 0.0 { spend / total } else { 0.0 },
            roi: per_spend(e.mean, spend),
            mroi: per_spend(bumped - e.mean, spend * MARGINAL_STEP),
            incremental_outcome: Interval {
                mean: e.mean,
                ci_lower: e.lo,
                ci_upper: e.hi,
            },
        }
    };
    let channels: Vec<OptimizationChannel> = result
        .allocations
        .iter()
        .map(|a| {
            let (ch, _) = resp
                .paid()
                .find(|(_, n)| *n == a.channel_name)
                .ok_or_else(|| {
                    AnalysisError::InvalidInput(format!("未知のチャネル: {}", a.channel_name))
                })?;
            let hist = a.historical_spend;
            let at = |m: f64| resp.outcomes(ch, &[m, m * (1.0 + MARGINAL_STEP)]);
            let mut curve = Curve::default();
            for (m, o) in CURVE.iter().zip(resp.outcomes(ch, &CURVE)) {
                curve.push(m * hist, &o);
            }
            Ok(OptimizationChannel {
                channel: a.channel_name.clone(),
                planned: side(&at(1.0), hist, result.historical_total_spend),
                optimized: side(
                    &at(a.spend_multiplier),
                    a.optimal_spend,
                    result.optimal_total_spend,
                ),
                spend_lower: bounds.0 * hist,
                spend_upper: bounds.1 * hist,
                curve,
            })
        })
        .collect::<Result<_, AnalysisError>>()?;
    let totals = |f: fn(&OptimizationChannel) -> &Allocation| {
        let spend: f64 = channels.iter().map(|c| f(c).spend).sum();
        let outcome: f64 = channels.iter().map(|c| f(c).incremental_outcome.mean).sum();
        Totals {
            spend,
            roi: (spend > 0.0).then(|| outcome / spend),
            incremental_outcome: outcome,
        }
    };
    let (target_roi, target_mroi) = match result.scenario {
        BudgetScenario::FixedBudget { .. } => (None, None),
        BudgetScenario::FlexibleTargetRoi { min_roi } => (Some(min_roi), None),
        BudgetScenario::FlexibleTargetMroi { min_mroi } => (None, Some(min_mroi)),
    };
    Ok(OptimizationReport {
        context,
        start_date: input.times.first().cloned().unwrap_or_default(),
        end_date: input.times.last().cloned().unwrap_or_default(),
        target_roi,
        target_mroi,
        n_chains: chains.len(),
        n_draws: chains.first().map_or(0, Vec::len),
        planned: totals(|c| &c.planned),
        optimized: totals(|c| &c.optimized),
        channels,
        warnings: vec![],
    })
}
