//! 応答グリッド事前計算（`ResponseGrid`）と固定・変動予算最適化（`BudgetOptimizer`）。

use meridian_backend::ConstrainedParams;
use meridian_data::{InputData, ScaledInputData};
use meridian_model::{ModelSpec, adstock_weights_into, apply_adstock_1d_values_into, hill_value};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::AnalysisError;

/// 応答グリッド事前計算の設定。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridConfig {
    /// 支出倍率の下限（既定 `0.0`、例: `0.1` で最大 90% 削減まで許容）。
    pub min_multiplier: f64,
    /// 支出倍率の上限（既定 `2.0`、例: `2.0` で最大 2 倍まで許容）。
    pub max_multiplier: f64,
    /// 支出倍率の刻み幅（既定 `0.02`）。
    pub multiplier_step: f64,
    /// 評価期間の開始インデックス（含む、既定 `0`）。
    pub start_time_idx: usize,
    /// 評価期間の終了インデックス（含まない、`None` なら全期間 `T`）。
    pub end_time_idx: Option<usize>,
}

impl Default for GridConfig {
    fn default() -> Self {
        Self {
            min_multiplier: 0.0,
            max_multiplier: 2.0,
            multiplier_step: 0.02,
            start_time_idx: 0,
            end_time_idx: None,
        }
    }
}

/// 1 チャネル分の事前計算済み応答曲線グリッド。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelResponseCurve {
    pub channel_name: String,
    /// 評価期間内の現状広告費（倍率 `1.0` のときの支出）。
    pub historical_spend: f64,
    /// 評価期間内の現状期待増分成果（倍率 `1.0` のときの事後平均）。
    pub historical_expected_outcome: f64,
    /// 支出倍率グリッド点（昇順）。
    pub multipliers: Vec<f64>,
    /// 各グリッド点での広告費 `historical_spend * multiplier`。
    pub spends: Vec<f64>,
    /// 各グリッド点での事後平均増分成果。
    pub expected_outcomes: Vec<f64>,
}

/// 全チャネルの事前計算済み応答グリッド。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseGrid {
    pub config: GridConfig,
    pub channels: Vec<ChannelResponseCurve>,
}

impl ResponseGrid {
    /// 入力データ・モデル仕様・復元済み事後サンプルから応答グリッドを並列事前計算する。
    pub fn build(
        input: &InputData,
        spec: &ModelSpec,
        constrained_chains: &[Vec<ConstrainedParams>],
        population_scaled_controls: Option<&[bool]>,
        config: GridConfig,
    ) -> Result<Self, AnalysisError> {
        if config.multiplier_step <= 0.0 || !config.multiplier_step.is_finite() {
            return Err(AnalysisError::InvalidInput(format!(
                "multiplier_step は正の有限値である必要があります: {}",
                config.multiplier_step
            )));
        }
        if config.min_multiplier < 0.0 || config.max_multiplier < config.min_multiplier {
            return Err(AnalysisError::InvalidInput(format!(
                "支出倍率の範囲が不正です: [{}, {}]",
                config.min_multiplier, config.max_multiplier
            )));
        }

        let scaled = ScaledInputData::from_input(input, population_scaled_controls)
            .map_err(|e| AnalysisError::InvalidInput(e.to_string()))?;

        let g = input.n_geos();
        let t = input.n_times();
        let tm = input.n_media_times();
        let m = input.n_media_channels();

        let end_t = config.end_time_idx.unwrap_or(t).min(t);
        let start_t = config.start_time_idx;
        if start_t >= end_t {
            return Err(AnalysisError::InvalidInput(format!(
                "評価期間 [{start_t}, {end_t}) が空です"
            )));
        }

        let all_draws: Vec<&ConstrainedParams> = constrained_chains.iter().flatten().collect();
        if all_draws.is_empty() {
            return Err(AnalysisError::InvalidInput("事後サンプルが空です".into()));
        }

        // グリッド倍率列の生成
        let mut multipliers = Vec::new();
        let mut mult = config.min_multiplier;
        while mult <= config.max_multiplier + 1e-12 {
            multipliers.push(mult.min(config.max_multiplier));
            mult += config.multiplier_step;
        }
        if multipliers.is_empty() {
            multipliers.push(1.0);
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

        let n_mult = multipliers.len();
        let inv_n_draws = 1.0 / (all_draws.len() as f64);

        let mut channels = Vec::with_capacity(m);
        for mi in 0..m {
            let mut media_series_g = vec![vec![0.0; tm]; g];
            let mut hist_spend = 0.0;
            for gi in 0..g {
                for ti in 0..tm {
                    media_series_g[gi][ti] = scaled.media_scaled.get(gi, ti, mi);
                }
                for ti in start_t..end_t {
                    hist_spend += input.media_spend.get(gi, ti, mi);
                }
            }

            // 全ドローにわたって rayon 並列化し、各スレッドでワークバッファを再利用。
            // 返り値は (historical_outcome_sum, grid_outcome_sums[n_mult])。
            let (hist_sum, grid_sums) = all_draws
                .par_iter()
                .fold(
                    || {
                        (
                            0.0_f64,
                            vec![0.0_f64; n_mult],
                            vec![0.0_f64; spec.max_lag + 1],
                            vec![0.0_f64; t],
                            vec![0.0_f64; tm],
                        )
                    },
                    |(mut acc_hist, mut acc_grid, mut w_buf, mut ad_buf, mut hill_buf), params| {
                        adstock_weights_into(
                            params.alpha_m[mi],
                            spec.max_lag,
                            spec.adstock_decay_type,
                            &mut w_buf,
                        );
                        let ec = params.ec_m[mi];
                        let slope = params.slope_m[mi];

                        for (gi, series) in media_series_g.iter().enumerate() {
                            let beta_gm = params.beta_gm[gi * m + mi];
                            if !spec.hill_before_adstock {
                                // アドストックは 1 回だけ計算し、全倍率へ使い回す
                                apply_adstock_1d_values_into(
                                    series,
                                    t,
                                    &w_buf,
                                    spec.max_lag,
                                    &mut ad_buf,
                                );
                                for ti in start_t..end_t {
                                    let scale = beta_gm * revenue_scale_gt[gi * t + ti];
                                    let a = ad_buf[ti];
                                    if a <= 0.0 {
                                        continue;
                                    }
                                    acc_hist += scale * hill_value(a, ec, slope);
                                    for (k, &mult_val) in multipliers.iter().enumerate() {
                                        if mult_val > 0.0 {
                                            acc_grid[k] +=
                                                scale * hill_value(a * mult_val, ec, slope);
                                        }
                                    }
                                }
                            } else {
                                // historical (1.0)
                                for ti in 0..tm {
                                    hill_buf[ti] = hill_value(series[ti], ec, slope);
                                }
                                apply_adstock_1d_values_into(
                                    &hill_buf,
                                    t,
                                    &w_buf,
                                    spec.max_lag,
                                    &mut ad_buf,
                                );
                                for ti in start_t..end_t {
                                    acc_hist +=
                                        beta_gm * revenue_scale_gt[gi * t + ti] * ad_buf[ti];
                                }
                                // 各倍率
                                for (k, &mult_val) in multipliers.iter().enumerate() {
                                    if mult_val <= 0.0 {
                                        continue;
                                    }
                                    for ti in 0..tm {
                                        hill_buf[ti] = hill_value(series[ti] * mult_val, ec, slope);
                                    }
                                    apply_adstock_1d_values_into(
                                        &hill_buf,
                                        t,
                                        &w_buf,
                                        spec.max_lag,
                                        &mut ad_buf,
                                    );
                                    for ti in start_t..end_t {
                                        acc_grid[k] +=
                                            beta_gm * revenue_scale_gt[gi * t + ti] * ad_buf[ti];
                                    }
                                }
                            }
                        }

                        (acc_hist, acc_grid, w_buf, ad_buf, hill_buf)
                    },
                )
                .map(|(h, g_sums, _, _, _)| (h, g_sums))
                .reduce(
                    || (0.0_f64, vec![0.0_f64; n_mult]),
                    |(h1, mut g1), (h2, g2)| {
                        for (a, b) in g1.iter_mut().zip(g2.iter()) {
                            *a += *b;
                        }
                        (h1 + h2, g1)
                    },
                );

            let historical_expected_outcome = hist_sum * inv_n_draws;
            let spends: Vec<f64> = multipliers.iter().map(|&x| hist_spend * x).collect();
            let expected_outcomes: Vec<f64> = grid_sums.iter().map(|&s| s * inv_n_draws).collect();

            channels.push(ChannelResponseCurve {
                channel_name: input.media_channels[mi].clone(),
                historical_spend: hist_spend,
                historical_expected_outcome,
                multipliers: multipliers.clone(),
                spends,
                expected_outcomes,
            });
        }

        // R&F チャネル（frequency 固定・reach 倍率スケーリング）
        let r = input.n_rf_channels();
        if let (Some(rc), Some(fr), Some(sp)) =
            (&scaled.reach_scaled, &input.frequency, &input.rf_spend)
        {
            for ri in 0..r {
                let mut rc_g = vec![vec![0.0; tm]; g];
                let mut fr_g = vec![vec![0.0; tm]; g];
                let mut hist_spend = 0.0;
                for gi in 0..g {
                    for ti in 0..tm {
                        rc_g[gi][ti] = rc.get(gi, ti, ri);
                        fr_g[gi][ti] = fr.get(gi, ti, ri);
                    }
                    for ti in start_t..end_t {
                        hist_spend += sp.get(gi, ti, ri);
                    }
                }

                let hist_sum: f64 = all_draws
                    .par_iter()
                    .map_init(
                        || (vec![0.0; spec.max_lag + 1], vec![0.0; t], vec![0.0; tm]),
                        |(w_buf, ad_buf, hill_buf), params| {
                            adstock_weights_into(
                                params.alpha_rf[ri],
                                spec.max_lag,
                                spec.adstock_decay_type,
                                w_buf,
                            );
                            let ec = params.ec_rf[ri];
                            let slope = params.slope_rf[ri];
                            let mut acc = 0.0;
                            for gi in 0..g {
                                let beta_grf = params.beta_grf[gi * r + ri];
                                for ti in 0..tm {
                                    hill_buf[ti] =
                                        rc_g[gi][ti] * hill_value(fr_g[gi][ti], ec, slope);
                                }
                                apply_adstock_1d_values_into(
                                    hill_buf,
                                    t,
                                    w_buf,
                                    spec.max_lag,
                                    ad_buf,
                                );
                                for ti in start_t..end_t {
                                    acc += beta_grf * revenue_scale_gt[gi * t + ti] * ad_buf[ti];
                                }
                            }
                            acc
                        },
                    )
                    .sum();

                let hist_outcome = hist_sum * inv_n_draws;
                let spends: Vec<f64> = multipliers.iter().map(|&k| hist_spend * k).collect();
                let expected_outcomes: Vec<f64> =
                    multipliers.iter().map(|&k| hist_outcome * k).collect();

                channels.push(ChannelResponseCurve {
                    channel_name: input.rf_channels[ri].clone(),
                    historical_spend: hist_spend,
                    historical_expected_outcome: hist_outcome,
                    multipliers: multipliers.clone(),
                    spends,
                    expected_outcomes,
                });
            }
        }

        Ok(Self { config, channels })
    }

    /// 現状の総広告費。
    pub fn historical_total_spend(&self) -> f64 {
        self.channels.iter().map(|c| c.historical_spend).sum()
    }

    /// 現状の総期待増分成果。
    pub fn historical_total_expected_outcome(&self) -> f64 {
        self.channels
            .iter()
            .map(|c| c.historical_expected_outcome)
            .sum()
    }
}

/// 予算最適化のシナリオ種別。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BudgetScenario {
    /// 固定予算シナリオ: 総予算を `total_budget` 以下に抑え、総期待増分成果を最大化する。
    FixedBudget { total_budget: f64 },
    /// 変動予算（目標総 ROI 制約）: 全体 ROI >= `min_roi` を満たしつつ総期待増分成果を最大化する。
    FlexibleTargetRoi { min_roi: f64 },
    /// 変動予算（目標チャネル限界 ROI 制約）: 各チャネルで `outcome - min_mroi * spend` を最大化する。
    FlexibleTargetMroi { min_mroi: f64 },
}

/// 1 チャネルの最適配分結果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelAllocation {
    pub channel_name: String,
    pub historical_spend: f64,
    pub optimal_spend: f64,
    pub spend_multiplier: f64,
    pub historical_expected_outcome: f64,
    pub optimal_expected_outcome: f64,
    pub optimal_roi: f64,
}

/// 予算最適化の全体結果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationResult {
    pub scenario: BudgetScenario,
    pub historical_total_spend: f64,
    pub optimal_total_spend: f64,
    pub historical_total_outcome: f64,
    pub optimal_total_outcome: f64,
    pub optimal_total_roi: f64,
    pub allocations: Vec<ChannelAllocation>,
}

/// 事前計算済みの `ResponseGrid` に対して予算最適化を実行する。
///
/// `budget_bins` は固定予算・目標 ROI シナリオで使用する動的計画法の予算離散化バケット数（既定目安 `2000`）。
pub fn optimize_budget(
    grid: &ResponseGrid,
    scenario: BudgetScenario,
    budget_bins: usize,
) -> Result<OptimizationResult, AnalysisError> {
    let m = grid.channels.len();
    if m == 0 {
        return Err(AnalysisError::InvalidInput(
            "最適化対象のチャネルが存在しません".into(),
        ));
    }

    let chosen_indices: Vec<usize> = match scenario {
        BudgetScenario::FlexibleTargetMroi { min_mroi } => {
            if !min_mroi.is_finite() || min_mroi < 0.0 {
                return Err(AnalysisError::InvalidInput(format!(
                    "min_mroi は非負の有限値である必要があります: {min_mroi}"
                )));
            }
            // 各チャネル独立に (expected_outcome - min_mroi * spend) を最大化
            grid.channels
                .iter()
                .map(|ch| {
                    let mut best_k = 0usize;
                    let mut best_obj = f64::NEG_INFINITY;
                    for k in 0..ch.spends.len() {
                        let obj = ch.expected_outcomes[k] - min_mroi * ch.spends[k];
                        if obj > best_obj {
                            best_obj = obj;
                            best_k = k;
                        }
                    }
                    best_k
                })
                .collect()
        }
        BudgetScenario::FixedBudget { total_budget } => {
            if !total_budget.is_finite() || total_budget < 0.0 {
                return Err(AnalysisError::InvalidInput(format!(
                    "total_budget は非負の有限値である必要があります: {total_budget}"
                )));
            }
            let bins = budget_bins.max(100);
            solve_dp_budget(grid, total_budget, bins, None)?
        }
        BudgetScenario::FlexibleTargetRoi { min_roi } => {
            if !min_roi.is_finite() || min_roi <= 0.0 {
                return Err(AnalysisError::InvalidInput(format!(
                    "min_roi は正の有限値である必要があります: {min_roi}"
                )));
            }
            let max_possible_budget: f64 = grid
                .channels
                .iter()
                .map(|c| c.spends.last().copied().unwrap_or(0.0))
                .sum();
            let bins = budget_bins.max(100);
            solve_dp_budget(grid, max_possible_budget, bins, Some(min_roi))?
        }
    };

    let mut allocations = Vec::with_capacity(m);
    let mut opt_spend_sum = 0.0;
    let mut opt_outcome_sum = 0.0;

    for (ch, &k) in grid.channels.iter().zip(chosen_indices.iter()) {
        let opt_spend = ch.spends[k];
        let opt_outcome = ch.expected_outcomes[k];
        let opt_roi = if opt_spend > 0.0 {
            opt_outcome / opt_spend
        } else {
            0.0
        };
        opt_spend_sum += opt_spend;
        opt_outcome_sum += opt_outcome;

        allocations.push(ChannelAllocation {
            channel_name: ch.channel_name.clone(),
            historical_spend: ch.historical_spend,
            optimal_spend: opt_spend,
            spend_multiplier: ch.multipliers[k],
            historical_expected_outcome: ch.historical_expected_outcome,
            optimal_expected_outcome: opt_outcome,
            optimal_roi: opt_roi,
        });
    }

    let optimal_total_roi = if opt_spend_sum > 0.0 {
        opt_outcome_sum / opt_spend_sum
    } else {
        0.0
    };

    Ok(OptimizationResult {
        scenario,
        historical_total_spend: grid.historical_total_spend(),
        optimal_total_spend: opt_spend_sum,
        historical_total_outcome: grid.historical_total_expected_outcome(),
        optimal_total_outcome: opt_outcome_sum,
        optimal_total_roi,
        allocations,
    })
}

/// 離散バケット動的計画法（多重選択ナップサック）で総予算上限 `max_budget` 以下の
/// 最適グリッドインデックス列を求める。`min_roi` が指定された場合は全体 ROI 制約を満たす
/// 最大増分成果のバケットを選択する。
fn solve_dp_budget(
    grid: &ResponseGrid,
    max_budget: f64,
    bins: usize,
    min_roi: Option<f64>,
) -> Result<Vec<usize>, AnalysisError> {
    let m = grid.channels.len();
    if max_budget <= 0.0 {
        return Ok(vec![0; m]);
    }
    let bin_width = max_budget / (bins as f64);

    // dp[b] = チャネル 0..=mi まで配分して予算バケット b を使ったときの最大増分成果
    let mut dp = vec![f64::NEG_INFINITY; bins + 1];
    dp[0] = 0.0;
    // choice[mi][b] = (選ばれたグリッド点 k, 前のバケット prev_b)
    let mut choice: Vec<Vec<(usize, usize)>> = Vec::with_capacity(m);

    for ch in &grid.channels {
        let mut next_dp = vec![f64::NEG_INFINITY; bins + 1];
        let mut ch_choice = vec![(0usize, 0usize); bins + 1];

        // 各グリッド点のバケット消費量（切り上げで予算超過を防止）
        let item_bins: Vec<usize> = ch
            .spends
            .iter()
            .map(|&s| (s / bin_width).ceil() as usize)
            .collect();

        for (k, &cost_bin) in item_bins.iter().enumerate() {
            if cost_bin > bins {
                continue;
            }
            let val = ch.expected_outcomes[k];
            for prev_b in 0..=(bins - cost_bin) {
                let prev_val = dp[prev_b];
                if prev_val == f64::NEG_INFINITY {
                    continue;
                }
                let new_b = prev_b + cost_bin;
                let cand = prev_val + val;
                if cand > next_dp[new_b] {
                    next_dp[new_b] = cand;
                    ch_choice[new_b] = (k, prev_b);
                }
            }
        }

        dp = next_dp;
        choice.push(ch_choice);
    }

    // 最適終端バケットの選択
    let mut best_b: Option<usize> = None;
    let mut best_val = f64::NEG_INFINITY;

    for b in 0..=bins {
        let val = dp[b];
        if val == f64::NEG_INFINITY {
            continue;
        }
        if let Some(target_roi) = min_roi {
            // バケットから実際の総支出をバックトラックせず上界予算 (b * bin_width) で判定しつつ、
            // 候補が良ければ厳密な総支出で ROI を確認する
            if !val.is_finite() || val <= best_val {
                continue;
            }
            let approx_spend = (b as f64) * bin_width;
            if approx_spend > 0.0 && val / approx_spend < target_roi * 0.99 {
                continue;
            }
            let indices = backtrack(&choice, b);
            let actual_spend: f64 = grid
                .channels
                .iter()
                .zip(indices.iter())
                .map(|(ch, &k)| ch.spends[k])
                .sum();
            let meets_roi = if actual_spend <= 0.0 {
                val <= 0.0
            } else {
                val / actual_spend >= target_roi
            };
            if meets_roi && val > best_val {
                best_val = val;
                best_b = Some(b);
            }
        } else if val > best_val {
            best_val = val;
            best_b = Some(b);
        }
    }

    let final_b = best_b.ok_or_else(|| {
        AnalysisError::InvalidInput(
            "指定された予算・ROI 制約を満たす実行可能解が見つかりませんでした".into(),
        )
    })?;

    Ok(backtrack(&choice, final_b))
}

fn backtrack(choice: &[Vec<(usize, usize)>], mut b: usize) -> Vec<usize> {
    let m = choice.len();
    let mut indices = vec![0usize; m];
    for mi in (0..m).rev() {
        let (k, prev_b) = choice[mi][b];
        indices[mi] = k;
        b = prev_b;
    }
    indices
}
