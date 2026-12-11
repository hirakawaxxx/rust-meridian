//! 事後サンプルからのチャネル別増分成果・ROI・限界 ROI（mROI）・貢献度集計とレポート出力。

use meridian_backend::ConstrainedParams;
use meridian_data::{InputData, ScaledInputData};
use meridian_model::{
    ModelSpec, adstock_weights_into, apply_adstock_1d_values_into, hill_value, transform_media_1d,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::AnalysisError;
use crate::diagnostics::{ModelDiagnostics, SummaryStats, diagnose_posterior};

/// 1 チャネルの業務指標（事後分布の要約統計）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelMetrics {
    pub channel_name: String,
    /// 総広告費 `Cost_m`。
    pub total_spend: f64,
    /// 広告費シェア（全チャネル合計に対する割合）。
    pub spend_share: f64,
    /// 増分成果（事後分布要約）。
    pub incremental_outcome: SummaryStats,
    /// 投資対効果 ROI = 増分成果 / 総広告費（事後分布要約）。
    pub roi: SummaryStats,
    /// 限界投資対効果 mROI（投下量を微小割合 `marginal_step` 増やしたときの追加増分成果 / 追加広告費）。
    pub mroi: SummaryStats,
    /// 総観測成果に対する貢献度比率（事後分布要約）。
    pub contribution_share: SummaryStats,
}

/// 推論結果の総合分析レポート（収束診断 + チャネル別指標 + ベースライン比率）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisReport {
    pub diagnostics: ModelDiagnostics,
    pub total_observed_outcome: f64,
    pub total_media_spend: f64,
    pub baseline_share: SummaryStats,
    pub channels: Vec<ChannelMetrics>,
}

impl AnalysisReport {
    /// JSON 文字列へシリアライズする。
    pub fn to_json(&self) -> Result<String, AnalysisError> {
        serde_json::to_string_pretty(self).map_err(|e| AnalysisError::Serialization(e.to_string()))
    }

    /// `mmm-studio` の `channel_metrics.csv` 形式（90% 信用区間）で CSV を生成する。
    pub fn to_channel_metrics_csv(&self) -> String {
        let mut out = String::from(
            "channel,roi_mean,roi_ci_lo,roi_ci_hi,incremental_outcome_mean,pct_of_contribution_mean\n",
        );
        for ch in &self.channels {
            out.push_str(&format!(
                "{},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                ch.channel_name,
                ch.roi.mean,
                ch.roi.q05,
                ch.roi.q95,
                ch.incremental_outcome.mean,
                ch.contribution_share.mean,
            ));
        }
        out
    }

    /// 人間が読みやすい Markdown レポートを生成する。
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("# Meridian Analysis Report\n\n");
        out.push_str("## Convergence Diagnostics\n\n");
        out.push_str(&format!(
            "- Chains: {} x {} draws\n- Total Divergences: {}\n- Max Split-R-hat: {:.4}\n- Min Bulk ESS: {:.1}\n\n",
            self.diagnostics.n_chains,
            self.diagnostics.n_draws_per_chain,
            self.diagnostics.total_divergences,
            self.diagnostics.max_r_hat,
            self.diagnostics.min_ess_bulk,
        ));

        out.push_str("## Channel Performance\n\n");
        out.push_str(
            "| Channel | Spend | Spend Share | ROI (Mean [5%-95%]) | mROI (Mean) | Contribution Share |\n",
        );
        out.push_str("| :--- | ---: | ---: | ---: | ---: | ---: |\n");
        for ch in &self.channels {
            out.push_str(&format!(
                "| {} | {:.2} | {:.1}% | {:.3} [{:.3}, {:.3}] | {:.3} | {:.1}% |\n",
                ch.channel_name,
                ch.total_spend,
                ch.spend_share * 100.0,
                ch.roi.mean,
                ch.roi.q05,
                ch.roi.q95,
                ch.mroi.mean,
                ch.contribution_share.mean * 100.0,
            ));
        }
        out.push_str(&format!(
            "\n- Baseline Share (Mean): {:.1}% (90% CI: [{:.1}%, {:.1}%])\n",
            self.baseline_share.mean * 100.0,
            self.baseline_share.q05 * 100.0,
            self.baseline_share.q95 * 100.0,
        ));
        out
    }
}

/// 指定チャネル `mi` に対し、スケーリング済みメディア投下量を `multiplier` 倍したときの
/// 1 サンプルあたりの増分成果を計算するヘルパー。
pub fn compute_channel_incremental_outcome_for_draw(
    media_series_g: &[Vec<f64>],
    revenue_scale_gt: &[f64],
    n_times: usize,
    params: &ConstrainedParams,
    mi: usize,
    n_media: usize,
    spec: &ModelSpec,
    multiplier: f64,
) -> f64 {
    let mut total = 0.0;
    for (gi, series) in media_series_g.iter().enumerate() {
        let scaled: Vec<f64> = if (multiplier - 1.0).abs() < f64::EPSILON {
            series.clone()
        } else {
            series.iter().map(|&v| v * multiplier).collect()
        };
        let tr = transform_media_1d(
            &scaled,
            n_times,
            params.alpha_m[mi],
            params.ec_m[mi],
            params.slope_m[mi],
            spec.max_lag,
            spec.adstock_decay_type,
            spec.hill_before_adstock,
        );
        let beta_gm = params.beta_gm[gi * n_media + mi];
        for ti in 0..n_times {
            total += beta_gm * revenue_scale_gt[gi * n_times + ti] * tr.values[ti];
        }
    }
    total
}

/// 入力データ・モデル仕様・復元済み事後サンプルから、収束診断とチャネル別業務指標を一括集計する。
///
/// `marginal_step` は mROI 算出時の微小増加率（例: `0.01` なら +1% 増加）。
pub fn analyze_posterior(
    input: &InputData,
    spec: &ModelSpec,
    constrained_chains: &[Vec<ConstrainedParams>],
    total_divergences: usize,
    population_scaled_controls: Option<&[bool]>,
    marginal_step: f64,
) -> Result<AnalysisReport, AnalysisError> {
    if marginal_step <= 0.0 || !marginal_step.is_finite() {
        return Err(AnalysisError::InvalidInput(format!(
            "marginal_step は正の有限値である必要があります: {marginal_step}"
        )));
    }

    let scaled = ScaledInputData::from_input(input, population_scaled_controls)
        .map_err(|e| AnalysisError::InvalidInput(e.to_string()))?;

    let g = input.n_geos();
    let t = input.n_times();
    let tm = input.n_media_times();
    let m = input.n_media_channels();

    // 収束診断
    let diagnostics = diagnose_posterior(
        constrained_chains,
        &input.media_channels,
        &input.control_variables,
        total_divergences,
    );

    // 観測総成果（revenue_per_kpi があれば収益換算）
    let mut total_observed_outcome = 0.0;
    for gi in 0..g {
        for ti in 0..t {
            let rpk = match &input.revenue_per_kpi {
                Some(arr) => arr.get(gi, ti),
                None => 1.0,
            };
            total_observed_outcome += input.kpi.get(gi, ti) * rpk;
        }
    }

    // revenue_scale_gt = u_{g,t}[Y] * p_g * s_Y
    let s_y = scaled.kpi_transformer.std;
    let mut revenue_scale_gt = vec![0.0; g * t];
    for gi in 0..g {
        let pop_sy = input.population[gi] * s_y;
        for ti in 0..t {
            let rpk = match &input.revenue_per_kpi {
                Some(arr) => arr.get(gi, ti),
                None => 1.0,
            };
            revenue_scale_gt[gi * t + ti] = rpk * pop_sy;
        }
    }

    // メディア時系列の展開とチャネル別総広告費（通常メディア + R&F）
    let r = input.n_rf_channels();
    let mut media_series = vec![vec![vec![0.0; tm]; g]; m];
    let mut spend_m = vec![0.0; m];
    for mi in 0..m {
        for gi in 0..g {
            for ti in 0..tm {
                media_series[mi][gi][ti] = scaled.media_scaled.get(gi, ti, mi);
            }
            for ti in 0..t {
                spend_m[mi] += input.media_spend.get(gi, ti, mi);
            }
        }
    }

    let mut reach_series = vec![vec![vec![0.0; tm]; g]; r];
    let mut freq_series = vec![vec![vec![0.0; tm]; g]; r];
    let mut spend_rf = vec![0.0; r];
    if let (Some(rc), Some(fr), Some(sp)) =
        (&scaled.reach_scaled, &input.frequency, &input.rf_spend)
    {
        for ri in 0..r {
            for gi in 0..g {
                for ti in 0..tm {
                    reach_series[ri][gi][ti] = rc.get(gi, ti, ri);
                    freq_series[ri][gi][ti] = fr.get(gi, ti, ri);
                }
                for ti in 0..t {
                    spend_rf[ri] += sp.get(gi, ti, ri);
                }
            }
        }
    }

    let total_media_spend: f64 = spend_m.iter().sum::<f64>() + spend_rf.iter().sum::<f64>();
    let total_paid_channels = m + r;

    let all_draws: Vec<&ConstrainedParams> = constrained_chains.iter().flatten().collect();
    let n_draws = all_draws.len();
    let bumped_mult = 1.0 + marginal_step;

    // 各ドローの (inc_m, roi_m, mroi_m, share_m, baseline_share) を rayon で並列計算
    type DrawChannelMetrics = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64);
    let per_draw: Vec<DrawChannelMetrics> = all_draws
        .par_iter()
        .map_init(
            || (vec![0.0; spec.max_lag + 1], vec![0.0; t], vec![0.0; tm]),
            |(w_buf, ad_buf, hill_buf), params| {
                let mut inc_v = Vec::with_capacity(total_paid_channels);
                let mut roi_v = Vec::with_capacity(total_paid_channels);
                let mut mroi_v = Vec::with_capacity(total_paid_channels);
                let mut share_v = Vec::with_capacity(total_paid_channels);
                let mut draw_media_share_sum = 0.0;

                for mi in 0..m {
                    adstock_weights_into(
                        params.alpha_m[mi],
                        spec.max_lag,
                        spec.adstock_decay_type,
                        w_buf,
                    );
                    let ec = params.ec_m[mi];
                    let slope = params.slope_m[mi];

                    let mut base_inc = 0.0;
                    let mut bumped_inc = 0.0;

                    for gi in 0..g {
                        let beta_gm = params.beta_gm[gi * m + mi];
                        let series = &media_series[mi][gi];
                        if !spec.hill_before_adstock {
                            // アドストックの線形性: Adstock(k * x) = k * Adstock(x)
                            apply_adstock_1d_values_into(series, t, w_buf, spec.max_lag, ad_buf);
                            for ti in 0..t {
                                let scale = beta_gm * revenue_scale_gt[gi * t + ti];
                                let a = ad_buf[ti];
                                base_inc += scale * hill_value(a, ec, slope);
                                bumped_inc += scale * hill_value(a * bumped_mult, ec, slope);
                            }
                        } else {
                            for ti in 0..tm {
                                hill_buf[ti] = hill_value(series[ti], ec, slope);
                            }
                            apply_adstock_1d_values_into(hill_buf, t, w_buf, spec.max_lag, ad_buf);
                            for ti in 0..t {
                                base_inc += beta_gm * revenue_scale_gt[gi * t + ti] * ad_buf[ti];
                            }

                            for ti in 0..tm {
                                hill_buf[ti] = hill_value(series[ti] * bumped_mult, ec, slope);
                            }
                            apply_adstock_1d_values_into(hill_buf, t, w_buf, spec.max_lag, ad_buf);
                            for ti in 0..t {
                                bumped_inc += beta_gm * revenue_scale_gt[gi * t + ti] * ad_buf[ti];
                            }
                        }
                    }

                    let cost = spend_m[mi];
                    let roi = if cost > 0.0 { base_inc / cost } else { 0.0 };
                    let mroi = if cost > 0.0 {
                        (bumped_inc - base_inc) / (cost * marginal_step)
                    } else {
                        0.0
                    };
                    let share = if total_observed_outcome.abs() > 0.0 {
                        base_inc / total_observed_outcome
                    } else {
                        0.0
                    };

                    inc_v.push(base_inc);
                    roi_v.push(roi);
                    mroi_v.push(mroi);
                    share_v.push(share);
                    draw_media_share_sum += share;
                }

                // R&F チャネル集計（frequency 固定・reach 線形スケーリング）
                for ri in 0..r {
                    adstock_weights_into(
                        params.alpha_rf[ri],
                        spec.max_lag,
                        spec.adstock_decay_type,
                        w_buf,
                    );
                    let ec = params.ec_rf[ri];
                    let slope = params.slope_rf[ri];
                    let mut base_inc = 0.0;

                    for gi in 0..g {
                        let beta_grf = params.beta_grf[gi * r + ri];
                        let rc_s = &reach_series[ri][gi];
                        let fr_s = &freq_series[ri][gi];
                        for ti in 0..tm {
                            hill_buf[ti] = rc_s[ti] * hill_value(fr_s[ti], ec, slope);
                        }
                        apply_adstock_1d_values_into(hill_buf, t, w_buf, spec.max_lag, ad_buf);
                        for ti in 0..t {
                            base_inc += beta_grf * revenue_scale_gt[gi * t + ti] * ad_buf[ti];
                        }
                    }

                    let cost = spend_rf[ri];
                    let roi = if cost > 0.0 { base_inc / cost } else { 0.0 };
                    let mroi = roi;
                    let share = if total_observed_outcome.abs() > 0.0 {
                        base_inc / total_observed_outcome
                    } else {
                        0.0
                    };
                    inc_v.push(base_inc);
                    roi_v.push(roi);
                    mroi_v.push(mroi);
                    share_v.push(share);
                    draw_media_share_sum += share;
                }

                (inc_v, roi_v, mroi_v, share_v, 1.0 - draw_media_share_sum)
            },
        )
        .collect();

    let mut inc_samples = vec![Vec::with_capacity(n_draws); total_paid_channels];
    let mut roi_samples = vec![Vec::with_capacity(n_draws); total_paid_channels];
    let mut mroi_samples = vec![Vec::with_capacity(n_draws); total_paid_channels];
    let mut share_samples = vec![Vec::with_capacity(n_draws); total_paid_channels];
    let mut baseline_share_samples = Vec::with_capacity(n_draws);

    for (inc_v, roi_v, mroi_v, share_v, base_sh) in per_draw {
        for idx in 0..total_paid_channels {
            inc_samples[idx].push(inc_v[idx]);
            roi_samples[idx].push(roi_v[idx]);
            mroi_samples[idx].push(mroi_v[idx]);
            share_samples[idx].push(share_v[idx]);
        }
        baseline_share_samples.push(base_sh);
    }

    let mut channels = Vec::with_capacity(total_paid_channels);
    for mi in 0..m {
        let spend_share = if total_media_spend > 0.0 {
            spend_m[mi] / total_media_spend
        } else {
            0.0
        };
        channels.push(ChannelMetrics {
            channel_name: input.media_channels[mi].clone(),
            total_spend: spend_m[mi],
            spend_share,
            incremental_outcome: SummaryStats::from_samples(&inc_samples[mi]),
            roi: SummaryStats::from_samples(&roi_samples[mi]),
            mroi: SummaryStats::from_samples(&mroi_samples[mi]),
            contribution_share: SummaryStats::from_samples(&share_samples[mi]),
        });
    }
    for ri in 0..r {
        let idx = m + ri;
        let spend_share = if total_media_spend > 0.0 {
            spend_rf[ri] / total_media_spend
        } else {
            0.0
        };
        channels.push(ChannelMetrics {
            channel_name: input.rf_channels[ri].clone(),
            total_spend: spend_rf[ri],
            spend_share,
            incremental_outcome: SummaryStats::from_samples(&inc_samples[idx]),
            roi: SummaryStats::from_samples(&roi_samples[idx]),
            mroi: SummaryStats::from_samples(&mroi_samples[idx]),
            contribution_share: SummaryStats::from_samples(&share_samples[idx]),
        });
    }

    Ok(AnalysisReport {
        diagnostics,
        total_observed_outcome,
        total_media_spend,
        baseline_share: SummaryStats::from_samples(&baseline_share_samples),
        channels,
    })
}
