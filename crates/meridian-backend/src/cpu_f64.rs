//! CPU `f64` 解析勾配による Meridian 対数事後確率バックエンド（基準リファレンス実装）。

use std::cell::RefCell;
use std::ops::Range;

use meridian_data::{InputData, ScaledInputData};
use meridian_model::{
    Distribution, KnotBasis, MediaEffectsDist, ModelSpec, PriorType, adstock_weights_and_grad_into,
    transform_media_1d, transform_media_1d_into, transform_rf_1d, transform_rf_1d_into,
};
use serde::{Deserialize, Serialize};

use crate::bijector::eval_prior_unconstrained;
use crate::{BackendError, LogPosteriorBackend};

/// 非制約パラメータベクトル内における各パラメータブロックの配置。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamLayout {
    pub n_geos: usize,
    pub n_times: usize,
    pub n_knots: usize,
    pub n_controls: usize,
    pub n_media: usize,
    pub n_rf: usize,
    pub n_organic: usize,
    pub n_non_media: usize,
    pub tau_g_excl_baseline: Range<usize>,
    pub knot_values: Range<usize>,
    pub gamma_c: Range<usize>,
    pub xi_c: Range<usize>,
    pub z_gc: Range<usize>,
    pub sigma: Range<usize>,
    pub roi_m: Range<usize>,
    pub eta_m: Range<usize>,
    pub alpha_m: Range<usize>,
    pub ec_m: Range<usize>,
    pub slope_m: Range<usize>,
    pub z_gm: Range<usize>,
    // R&F チャネル
    pub roi_rf: Range<usize>,
    pub eta_rf: Range<usize>,
    pub alpha_rf: Range<usize>,
    pub ec_rf: Range<usize>,
    pub slope_rf: Range<usize>,
    pub z_grf: Range<usize>,
    // オーガニック媒体
    pub beta_om: Range<usize>,
    pub eta_om: Range<usize>,
    pub alpha_om: Range<usize>,
    pub ec_om: Range<usize>,
    pub slope_om: Range<usize>,
    pub z_gom: Range<usize>,
    // 非メディア施策
    pub gamma_n: Range<usize>,
    pub xi_n: Range<usize>,
    pub z_gn: Range<usize>,
    pub total_dim: usize,
}

impl ParamLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        n_geos: usize,
        n_times: usize,
        n_knots: usize,
        n_controls: usize,
        n_media: usize,
        n_rf: usize,
        n_organic: usize,
        n_non_media: usize,
        spec: &ModelSpec,
    ) -> Self {
        let mut cursor = 0usize;
        let mut alloc = |len: usize| -> Range<usize> {
            let start = cursor;
            cursor += len;
            start..cursor
        };

        let has_geo = n_geos > 1;
        let tau_g_excl_baseline = alloc(n_geos.saturating_sub(1));
        let knot_values = alloc(n_knots);
        let gamma_c = alloc(n_controls);
        let xi_c = alloc(if has_geo { n_controls } else { 0 });
        let z_gc = alloc(if has_geo { n_geos * n_controls } else { 0 });
        let sigma = alloc(if spec.unique_sigma_for_each_geo {
            n_geos
        } else {
            1
        });

        // 通常有料メディア
        let roi_m = alloc(n_media);
        let eta_m = alloc(if has_geo { n_media } else { 0 });
        let alpha_m = alloc(n_media);
        let ec_m = alloc(n_media);
        let slope_m_fixed = spec.prior.slope_m.is_all_deterministic();
        let slope_m = alloc(if slope_m_fixed { 0 } else { n_media });
        let z_gm = alloc(if has_geo { n_geos * n_media } else { 0 });

        // 有料 R&F チャネル
        let roi_rf = alloc(n_rf);
        let eta_rf = alloc(if has_geo { n_rf } else { 0 });
        let alpha_rf = alloc(n_rf);
        let ec_rf = alloc(n_rf);
        let slope_rf_fixed = spec.prior.slope_rf.is_all_deterministic();
        let slope_rf = alloc(if slope_rf_fixed { 0 } else { n_rf });
        let z_grf = alloc(if has_geo { n_geos * n_rf } else { 0 });

        // オーガニック媒体
        let beta_om = alloc(n_organic);
        let eta_om = alloc(if has_geo { n_organic } else { 0 });
        let alpha_om = alloc(n_organic);
        let ec_om = alloc(n_organic);
        let slope_om_fixed = spec.prior.slope_om.is_all_deterministic();
        let slope_om = alloc(if slope_om_fixed { 0 } else { n_organic });
        let z_gom = alloc(if has_geo { n_geos * n_organic } else { 0 });

        // 非メディア施策
        let gamma_n = alloc(n_non_media);
        let xi_n = alloc(if has_geo { n_non_media } else { 0 });
        let z_gn = alloc(if has_geo { n_geos * n_non_media } else { 0 });

        Self {
            n_geos,
            n_times,
            n_knots,
            n_controls,
            n_media,
            n_rf,
            n_organic,
            n_non_media,
            tau_g_excl_baseline,
            knot_values,
            gamma_c,
            xi_c,
            z_gc,
            sigma,
            roi_m,
            eta_m,
            alpha_m,
            ec_m,
            slope_m,
            z_gm,
            roi_rf,
            eta_rf,
            alpha_rf,
            ec_rf,
            slope_rf,
            z_grf,
            beta_om,
            eta_om,
            alpha_om,
            ec_om,
            slope_om,
            z_gom,
            gamma_n,
            xi_n,
            z_gn,
            total_dim: cursor,
        }
    }
}

/// 非制約サンプルから復元された制約空間上の Meridian パラメータ。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstrainedParams {
    /// 基準地域（index 0 = 0.0）を含む地域切片（長さ `G`）。
    pub tau_g: Vec<f64>,
    /// 時間ノット値（長さ `K`）。
    pub knot_values: Vec<f64>,
    /// 統制変数係数（階層平均、長さ `C`）。
    pub gamma_c: Vec<f64>,
    /// 統制変数の地域間標準偏差 `xi_c`（長さ `C`、単一地域時は 0.0）。
    #[serde(default)]
    pub xi_c: Vec<f64>,
    /// 地域×統制変数係数 `gamma_gc`（行優先 `G × C`）。
    #[serde(default)]
    pub gamma_gc: Vec<f64>,
    /// 残差標準偏差（長さ `1` または `G`）。
    pub sigma: Vec<f64>,
    /// チャネル別 ROI（長さ `M`）。
    pub roi_m: Vec<f64>,
    /// チャネル別の地域間標準偏差（長さ `M`、単一地域時は 0.0）。
    pub eta_m: Vec<f64>,
    /// チャネル別アドストック減衰率（長さ `M`）。
    pub alpha_m: Vec<f64>,
    /// チャネル別ヒル半飽和点（長さ `M`）。
    pub ec_m: Vec<f64>,
    /// チャネル別ヒル傾き（長さ `M`）。
    pub slope_m: Vec<f64>,
    /// ROI から逆算された階層平均メディア係数 `beta_m`（長さ `M`）。
    pub beta_m: Vec<f64>,
    /// 地域別メディア係数 `beta_{g,m}`（行優先 `G * M`）。
    pub beta_gm: Vec<f64>,
    /// R&F チャネル別 ROI（長さ `R`）。
    #[serde(default)]
    pub roi_rf: Vec<f64>,
    /// R&F チャネル別地域間標準偏差（長さ `R`）。
    #[serde(default)]
    pub eta_rf: Vec<f64>,
    /// R&F アドストック減衰率（長さ `R`）。
    #[serde(default)]
    pub alpha_rf: Vec<f64>,
    /// R&F ヒル半飽和点（長さ `R`）。
    #[serde(default)]
    pub ec_rf: Vec<f64>,
    /// R&F ヒル傾き（長さ `R`）。
    #[serde(default)]
    pub slope_rf: Vec<f64>,
    /// R&F 階層平均係数 `beta_rf`（長さ `R`）。
    #[serde(default)]
    pub beta_rf: Vec<f64>,
    /// R&F 地域別係数 `beta_{g,r}`（行優先 `G * R`）。
    #[serde(default)]
    pub beta_grf: Vec<f64>,
    /// オーガニック媒体係数 `beta_om`（長さ `O`）。
    #[serde(default)]
    pub beta_om: Vec<f64>,
    /// オーガニック媒体地域間標準偏差 `eta_om`（長さ `O`）。
    #[serde(default)]
    pub eta_om: Vec<f64>,
    /// オーガニック媒体アドストック減衰率（長さ `O`）。
    #[serde(default)]
    pub alpha_om: Vec<f64>,
    /// オーガニック媒体ヒル半飽和点（長さ `O`）。
    #[serde(default)]
    pub ec_om: Vec<f64>,
    /// オーガニック媒体ヒル傾き（長さ `O`）。
    #[serde(default)]
    pub slope_om: Vec<f64>,
    /// オーガニック媒体地域別係数 `beta_{g,o}`（行優先 `G * O`）。
    #[serde(default)]
    pub beta_gom: Vec<f64>,
    /// 非メディア施策係数（階層平均 `gamma_n`、長さ `N`）。
    #[serde(default)]
    pub gamma_n: Vec<f64>,
    /// 非メディア施策の地域間標準偏差 `xi_n`（長さ `N`、単一地域時は 0.0）。
    #[serde(default)]
    pub xi_n: Vec<f64>,
    /// 地域×非メディア施策係数 `gamma_gn`（行優先 `G × N`）。
    #[serde(default)]
    pub gamma_gn: Vec<f64>,
}

/// CPU `f64` による解析勾配ベースの対数事後確率バックエンド。
#[derive(Debug, Clone)]
pub struct CpuF64Backend {
    spec: ModelSpec,
    knot_basis: KnotBasis,
    layout: ParamLayout,
    baseline_geo: usize,
    holdout_mask: Option<Vec<bool>>,
    kpi_scaled: Vec<f64>,
    controls_scaled: Vec<f64>,
    media_series: Vec<Vec<Vec<f64>>>,
    reach_series: Vec<Vec<Vec<f64>>>,
    freq_series: Vec<Vec<Vec<f64>>>,
    organic_series: Vec<Vec<Vec<f64>>>,
    non_media_scaled: Vec<f64>,
    revenue_scale_gt: Vec<f64>,
    total_cost_m: Vec<f64>,
    total_cost_rf: Vec<f64>,
}

impl CpuF64Backend {
    /// 生の `InputData` と `ModelSpec` から前処理済みの `CpuF64Backend` を構築する。
    pub fn new(
        input: &InputData,
        spec: ModelSpec,
        population_scaled_controls: Option<&[bool]>,
    ) -> Result<Self, BackendError> {
        let scaled = ScaledInputData::from_input(input, population_scaled_controls)
            .map_err(|e| BackendError::NumericalError(e.to_string()))?;

        let g = input.n_geos();
        let t = input.n_times();
        let tm = input.n_media_times();
        let m = input.n_media_channels();
        let c = input.n_controls();
        let r = input.n_rf_channels();
        let o = input.n_organic_media_channels();
        let n = input.n_non_media_treatments();

        let knot_basis = if let Some(ref positions) = spec.knot_positions {
            let pos_f64: Vec<f64> = positions.iter().map(|&p| p as f64).collect();
            KnotBasis::from_positions(t, pos_f64)
        } else {
            match spec.n_knots {
                Some(k) => KnotBasis::from_n_knots(t, k),
                None => KnotBasis::default_for(g, t),
            }
        };
        let baseline_geo = spec.baseline_geo.unwrap_or(0);
        if baseline_geo >= g {
            return Err(BackendError::NumericalError(format!(
                "baseline_geo ({baseline_geo}) が地域数 ({g}) の範囲外です"
            )));
        }
        let holdout_mask = match &spec.holdout_mask {
            Some(mask) => {
                if mask.len() != g * t {
                    return Err(BackendError::DimensionMismatch {
                        expected: g * t,
                        actual: mask.len(),
                    });
                }
                Some(mask.clone())
            }
            None => None,
        };
        let layout = ParamLayout::build(g, t, knot_basis.n_knots(), c, m, r, o, n, &spec);

        let mut media_series = vec![vec![vec![0.0; tm]; g]; m];
        for mi in 0..m {
            for gi in 0..g {
                for ti in 0..tm {
                    media_series[mi][gi][ti] = scaled.media_scaled.get(gi, ti, mi);
                }
            }
        }

        let mut reach_series = vec![vec![vec![0.0; tm]; g]; r];
        let mut freq_series = vec![vec![vec![0.0; tm]; g]; r];
        if let (Some(reach), Some(freq)) = (&scaled.reach_scaled, &scaled.frequency_raw) {
            for ri in 0..r {
                for gi in 0..g {
                    for ti in 0..tm {
                        reach_series[ri][gi][ti] = reach.get(gi, ti, ri);
                        freq_series[ri][gi][ti] = freq.get(gi, ti, ri);
                    }
                }
            }
        }

        let mut organic_series = vec![vec![vec![0.0; tm]; g]; o];
        if let Some(om) = &scaled.organic_media_scaled {
            for oi in 0..o {
                for gi in 0..g {
                    for ti in 0..tm {
                        organic_series[oi][gi][ti] = om.get(gi, ti, oi);
                    }
                }
            }
        }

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

        let mut total_cost_m = vec![0.0; m];
        for mi in 0..m {
            let mut sum = 0.0;
            for gi in 0..g {
                for ti in 0..t {
                    sum += input.media_spend.get(gi, ti, mi);
                }
            }
            if sum <= 0.0 {
                return Err(BackendError::NumericalError(format!(
                    "チャネル {mi} の総広告費が 0 以下です"
                )));
            }
            total_cost_m[mi] = sum;
        }

        let mut total_cost_rf = vec![0.0; r];
        if let Some(rf_spend) = &input.rf_spend {
            for ri in 0..r {
                let mut sum = 0.0;
                for gi in 0..g {
                    for ti in 0..t {
                        sum += rf_spend.get(gi, ti, ri);
                    }
                }
                if sum <= 0.0 {
                    return Err(BackendError::NumericalError(format!(
                        "R&F チャネル {ri} の総広告費が 0 以下です"
                    )));
                }
                total_cost_rf[ri] = sum;
            }
        }

        let controls_scaled = match &scaled.controls_scaled {
            Some(arr) => arr.as_slice().to_vec(),
            None => Vec::new(),
        };
        let non_media_scaled = match &scaled.non_media_scaled {
            Some(arr) => arr.as_slice().to_vec(),
            None => Vec::new(),
        };

        Ok(Self {
            spec,
            knot_basis,
            layout,
            baseline_geo,
            holdout_mask,
            kpi_scaled: scaled.kpi_scaled.as_slice().to_vec(),
            controls_scaled,
            media_series,
            reach_series,
            freq_series,
            organic_series,
            non_media_scaled,
            revenue_scale_gt,
            total_cost_m,
            total_cost_rf,
        })
    }

    pub fn layout(&self) -> &ParamLayout {
        &self.layout
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// 時間切片の補間に使うノット配置。
    pub fn knot_basis(&self) -> &KnotBasis {
        &self.knot_basis
    }

    /// 非制約位置ベクトルから制約空間のパラメータを復元する。
    pub fn constrain(&self, position: &[f64]) -> Result<ConstrainedParams, BackendError> {
        if position.len() != self.layout.total_dim {
            return Err(BackendError::DimensionMismatch {
                expected: self.layout.total_dim,
                actual: position.len(),
            });
        }
        let l = &self.layout;
        let g = l.n_geos;
        let t = l.n_times;
        let c = l.n_controls;
        let m = l.n_media;
        let r = l.n_rf;
        let o = l.n_organic;
        let n = l.n_non_media;
        let prior = &self.spec.prior;

        let mut tau_g = vec![0.0; g];
        let mut excl_idx = 0usize;
        for gi in 0..g {
            if gi == self.baseline_geo {
                tau_g[gi] = 0.0;
            } else {
                let u = position[l.tau_g_excl_baseline.start + excl_idx];
                tau_g[gi] = eval_prior_unconstrained(u, prior.tau_g_excl_baseline).value;
                excl_idx += 1;
            }
        }
        let knot_values: Vec<f64> = position[l.knot_values.clone()]
            .iter()
            .map(|&u| eval_prior_unconstrained(u, prior.knot_values).value)
            .collect();
        let gamma_c: Vec<f64> = position[l.gamma_c.clone()]
            .iter()
            .map(|&u| eval_prior_unconstrained(u, prior.gamma_c).value)
            .collect();
        let xi_c: Vec<f64> = if g > 1 {
            position[l.xi_c.clone()]
                .iter()
                .map(|&u| eval_prior_unconstrained(u, prior.xi_c).value)
                .collect()
        } else {
            vec![0.0; c]
        };
        let mut gamma_gc = vec![0.0; g * c];
        for gi in 0..g {
            for ci in 0..c {
                gamma_gc[gi * c + ci] = if g > 1 {
                    gamma_c[ci] + xi_c[ci] * position[l.z_gc.start + gi * c + ci]
                } else {
                    gamma_c[ci]
                };
            }
        }
        let sigma: Vec<f64> = position[l.sigma.clone()]
            .iter()
            .map(|&u| eval_prior_unconstrained(u, prior.sigma).value)
            .collect();

        // 通常メディア
        let mut roi_m = vec![0.0; m];
        let mut eta_m = vec![0.0; m];
        let mut alpha_m = vec![0.0; m];
        let mut ec_m = vec![0.0; m];
        let mut slope_m = vec![0.0; m];
        let mut beta_m = vec![0.0; m];
        let mut beta_gm = vec![0.0; g * m];

        for mi in 0..m {
            eta_m[mi] = if g > 1 {
                eval_prior_unconstrained(position[l.eta_m.start + mi], prior.eta_m.at(mi)).value
            } else {
                0.0
            };
            alpha_m[mi] =
                eval_prior_unconstrained(position[l.alpha_m.start + mi], prior.alpha_m.at(mi))
                    .value;
            ec_m[mi] =
                eval_prior_unconstrained(position[l.ec_m.start + mi], prior.ec_m.at(mi)).value;
            slope_m[mi] = match prior.slope_m.at(mi) {
                Distribution::Deterministic { value } => value,
                dist => eval_prior_unconstrained(position[l.slope_m.start + mi], dist).value,
            };

            let mut m_sum_g = vec![0.0; g];
            for gi in 0..g {
                let tr = transform_media_1d(
                    &self.media_series[mi][gi],
                    t,
                    alpha_m[mi],
                    ec_m[mi],
                    slope_m[mi],
                    self.spec.max_lag,
                    self.spec.adstock_decay_type,
                    self.spec.hill_before_adstock,
                );
                m_sum_g[gi] = (0..t)
                    .map(|ti| self.revenue_scale_gt[gi * t + ti] * tr.values[ti])
                    .sum();
            }
            let z_g: Vec<f64> = (0..g)
                .map(|gi| {
                    if g > 1 {
                        position[l.z_gm.start + gi * m + mi]
                    } else {
                        0.0
                    }
                })
                .collect();

            match self.spec.media_prior_type {
                PriorType::Roi => {
                    let roi =
                        eval_prior_unconstrained(position[l.roi_m.start + mi], prior.roi_m.at(mi))
                            .value;
                    roi_m[mi] = roi;
                    let (bm, bg) = solve_roi_betas(
                        roi,
                        self.total_cost_m[mi],
                        eta_m[mi],
                        &z_g,
                        &m_sum_g,
                        self.spec.media_effects_dist,
                    )?;
                    beta_m[mi] = bm;
                    for gi in 0..g {
                        beta_gm[gi * m + mi] = bg[gi];
                    }
                }
                PriorType::Coefficient => {
                    let bm =
                        eval_prior_unconstrained(position[l.roi_m.start + mi], prior.beta_m.at(mi))
                            .value;
                    beta_m[mi] = bm;
                    let mut total_inc = 0.0;
                    for gi in 0..g {
                        let bg = match self.spec.media_effects_dist {
                            MediaEffectsDist::LogNormal => bm * (eta_m[mi] * z_g[gi]).exp(),
                            MediaEffectsDist::Normal => bm + eta_m[mi] * z_g[gi],
                        };
                        beta_gm[gi * m + mi] = bg;
                        total_inc += bg * m_sum_g[gi];
                    }
                    roi_m[mi] = total_inc / self.total_cost_m[mi];
                }
            }
        }

        // R&F チャネル
        let mut roi_rf = vec![0.0; r];
        let mut eta_rf = vec![0.0; r];
        let mut alpha_rf = vec![0.0; r];
        let mut ec_rf = vec![0.0; r];
        let mut slope_rf = vec![0.0; r];
        let mut beta_rf = vec![0.0; r];
        let mut beta_grf = vec![0.0; g * r];

        for ri in 0..r {
            eta_rf[ri] = if g > 1 {
                eval_prior_unconstrained(position[l.eta_rf.start + ri], prior.eta_rf.at(ri)).value
            } else {
                0.0
            };
            alpha_rf[ri] =
                eval_prior_unconstrained(position[l.alpha_rf.start + ri], prior.alpha_rf.at(ri))
                    .value;
            ec_rf[ri] =
                eval_prior_unconstrained(position[l.ec_rf.start + ri], prior.ec_rf.at(ri)).value;
            slope_rf[ri] = match prior.slope_rf.at(ri) {
                Distribution::Deterministic { value } => value,
                dist => eval_prior_unconstrained(position[l.slope_rf.start + ri], dist).value,
            };

            let mut m_sum_g = vec![0.0; g];
            for gi in 0..g {
                let tr = transform_rf_1d(
                    &self.reach_series[ri][gi],
                    &self.freq_series[ri][gi],
                    t,
                    alpha_rf[ri],
                    ec_rf[ri],
                    slope_rf[ri],
                    self.spec.max_lag,
                    self.spec.adstock_decay_type,
                );
                m_sum_g[gi] = (0..t)
                    .map(|ti| self.revenue_scale_gt[gi * t + ti] * tr.values[ti])
                    .sum();
            }
            let z_g: Vec<f64> = (0..g)
                .map(|gi| {
                    if g > 1 {
                        position[l.z_grf.start + gi * r + ri]
                    } else {
                        0.0
                    }
                })
                .collect();

            match self.spec.rf_prior_type {
                PriorType::Roi => {
                    let roi = eval_prior_unconstrained(
                        position[l.roi_rf.start + ri],
                        prior.roi_rf.at(ri),
                    )
                    .value;
                    roi_rf[ri] = roi;
                    let (bm, bg) = solve_roi_betas(
                        roi,
                        self.total_cost_rf[ri],
                        eta_rf[ri],
                        &z_g,
                        &m_sum_g,
                        self.spec.media_effects_dist,
                    )?;
                    beta_rf[ri] = bm;
                    for gi in 0..g {
                        beta_grf[gi * r + ri] = bg[gi];
                    }
                }
                PriorType::Coefficient => {
                    let bm = eval_prior_unconstrained(
                        position[l.roi_rf.start + ri],
                        prior.beta_rf.at(ri),
                    )
                    .value;
                    beta_rf[ri] = bm;
                    let mut total_inc = 0.0;
                    for gi in 0..g {
                        let bg = match self.spec.media_effects_dist {
                            MediaEffectsDist::LogNormal => bm * (eta_rf[ri] * z_g[gi]).exp(),
                            MediaEffectsDist::Normal => bm + eta_rf[ri] * z_g[gi],
                        };
                        beta_grf[gi * r + ri] = bg;
                        total_inc += bg * m_sum_g[gi];
                    }
                    roi_rf[ri] = total_inc / self.total_cost_rf[ri];
                }
            }
        }

        // オーガニック媒体
        let beta_om: Vec<f64> = (0..o)
            .map(|oi| {
                eval_prior_unconstrained(position[l.beta_om.start + oi], prior.beta_om.at(oi)).value
            })
            .collect();
        let eta_om: Vec<f64> = if g > 1 {
            (0..o)
                .map(|oi| {
                    eval_prior_unconstrained(position[l.eta_om.start + oi], prior.eta_om.at(oi))
                        .value
                })
                .collect()
        } else {
            vec![0.0; o]
        };
        let alpha_om: Vec<f64> = (0..o)
            .map(|oi| {
                eval_prior_unconstrained(position[l.alpha_om.start + oi], prior.alpha_om.at(oi))
                    .value
            })
            .collect();
        let ec_om: Vec<f64> = (0..o)
            .map(|oi| {
                eval_prior_unconstrained(position[l.ec_om.start + oi], prior.ec_om.at(oi)).value
            })
            .collect();
        let slope_om: Vec<f64> = (0..o)
            .map(|oi| match prior.slope_om.at(oi) {
                Distribution::Deterministic { value } => value,
                dist => eval_prior_unconstrained(position[l.slope_om.start + oi], dist).value,
            })
            .collect();
        let mut beta_gom = vec![0.0; g * o];
        for oi in 0..o {
            for gi in 0..g {
                let z = if g > 1 {
                    position[l.z_gom.start + gi * o + oi]
                } else {
                    0.0
                };
                beta_gom[gi * o + oi] = match self.spec.media_effects_dist {
                    MediaEffectsDist::LogNormal => beta_om[oi] * (eta_om[oi] * z).exp(),
                    MediaEffectsDist::Normal => beta_om[oi] + eta_om[oi] * z,
                };
            }
        }

        let gamma_n: Vec<f64> = position[l.gamma_n.clone()]
            .iter()
            .map(|&u| eval_prior_unconstrained(u, prior.gamma_n).value)
            .collect();
        let xi_n: Vec<f64> = if g > 1 {
            position[l.xi_n.clone()]
                .iter()
                .map(|&u| eval_prior_unconstrained(u, prior.xi_n).value)
                .collect()
        } else {
            vec![0.0; n]
        };
        let mut gamma_gn = vec![0.0; g * n];
        for gi in 0..g {
            for ni in 0..n {
                gamma_gn[gi * n + ni] = if g > 1 {
                    gamma_n[ni] + xi_n[ni] * position[l.z_gn.start + gi * n + ni]
                } else {
                    gamma_n[ni]
                };
            }
        }

        Ok(ConstrainedParams {
            tau_g,
            knot_values,
            gamma_c,
            xi_c,
            gamma_gc,
            sigma,
            roi_m,
            eta_m,
            alpha_m,
            ec_m,
            slope_m,
            beta_m,
            beta_gm,
            roi_rf,
            eta_rf,
            alpha_rf,
            ec_rf,
            slope_rf,
            beta_rf,
            beta_grf,
            beta_om,
            eta_om,
            alpha_om,
            ec_om,
            slope_om,
            beta_gom,
            gamma_n,
            xi_n,
            gamma_gn,
        })
    }
}

fn solve_roi_betas(
    roi: f64,
    total_cost: f64,
    eta: f64,
    z_g: &[f64],
    m_sum_g: &[f64],
    dist: MediaEffectsDist,
) -> Result<(f64, Vec<f64>), BackendError> {
    let g = m_sum_g.len();
    let target_inc = roi * total_cost;
    match dist {
        MediaEffectsDist::LogNormal => {
            let mut w_g = vec![1.0; g];
            let mut denom = 0.0;
            for gi in 0..g {
                let w = (eta * z_g[gi]).exp();
                w_g[gi] = w;
                denom += w * m_sum_g[gi];
            }
            if denom <= 0.0 || !denom.is_finite() {
                return Err(BackendError::NumericalError(
                    "ROI 再パラメータ化の分母が非正または非有限です".into(),
                ));
            }
            let ratio = target_inc / denom;
            let beta_g = w_g.iter().map(|&w| ratio * w).collect();
            Ok((ratio.ln(), beta_g))
        }
        MediaEffectsDist::Normal => {
            let mut denom = 0.0;
            let mut z_m_sum = 0.0;
            for gi in 0..g {
                denom += m_sum_g[gi];
                z_m_sum += z_g[gi] * m_sum_g[gi];
            }
            if denom <= 0.0 || !denom.is_finite() {
                return Err(BackendError::NumericalError(
                    "ROI 再パラメータ化の分母が非正または非有限です".into(),
                ));
            }
            let bm = (target_inc - eta * z_m_sum) / denom;
            let beta_g = z_g.iter().map(|&z| bm + eta * z).collect();
            Ok((bm, beta_g))
        }
    }
}

#[derive(Default)]
struct RoiChannelCache {
    h_gt: Vec<f64>,
    dh_dalpha_gt: Vec<f64>,
    dh_dec_gt: Vec<f64>,
    dh_dslope_gt: Vec<f64>,
    m_sum_g: Vec<f64>,
    w_g: Vec<f64>,
    denom: f64,
    beta_g: Vec<f64>,
}

impl RoiChannelCache {
    fn resize(&mut self, g: usize, gt: usize, need_slope_grad: bool) {
        self.h_gt.resize(gt, 0.0);
        self.dh_dalpha_gt.resize(gt, 0.0);
        self.dh_dec_gt.resize(gt, 0.0);
        if need_slope_grad {
            self.dh_dslope_gt.resize(gt, 0.0);
        } else {
            self.dh_dslope_gt.clear();
        }
        self.m_sum_g.resize(g, 0.0);
        self.w_g.resize(g, 1.0);
        self.beta_g.resize(g, 0.0);
    }
}

#[derive(Default)]
struct OrganicChannelCache {
    h_gt: Vec<f64>,
    dh_dalpha_gt: Vec<f64>,
    dh_dec_gt: Vec<f64>,
    dh_dslope_gt: Vec<f64>,
    w_g: Vec<f64>,
    beta_g: Vec<f64>,
}

impl OrganicChannelCache {
    fn resize(&mut self, g: usize, gt: usize, need_slope_grad: bool) {
        self.h_gt.resize(gt, 0.0);
        self.dh_dalpha_gt.resize(gt, 0.0);
        self.dh_dec_gt.resize(gt, 0.0);
        if need_slope_grad {
            self.dh_dslope_gt.resize(gt, 0.0);
        } else {
            self.dh_dslope_gt.clear();
        }
        self.w_g.resize(g, 1.0);
        self.beta_g.resize(g, 0.0);
    }
}

/// `logp_and_grad` の 1 評価で使う作業領域をスレッド単位で再利用するためのスクラッチ構造体。
#[derive(Default)]
struct EvalScratch {
    tau_g: Vec<f64>,
    tau_dx: Vec<f64>,
    tau_pos_map: Vec<Option<usize>>,
    knot_vals: Vec<f64>,
    knot_dx: Vec<f64>,
    gamma_c: Vec<f64>,
    gamma_dx: Vec<f64>,
    xi_c: Vec<f64>,
    xi_c_dx: Vec<f64>,
    gamma_gc: Vec<f64>,
    gamma_n: Vec<f64>,
    gamma_n_dx: Vec<f64>,
    xi_n: Vec<f64>,
    xi_n_dx: Vec<f64>,
    gamma_gn: Vec<f64>,
    sigma_vals: Vec<f64>,
    sigma_dx: Vec<f64>,

    roi_m: Vec<f64>,
    roi_dx: Vec<f64>,
    eta_m: Vec<f64>,
    eta_dx: Vec<f64>,
    alpha_m: Vec<f64>,
    alpha_dx: Vec<f64>,
    ec_m: Vec<f64>,
    ec_dx: Vec<f64>,
    slope_m: Vec<f64>,
    slope_dx: Vec<f64>,

    roi_rf: Vec<f64>,
    roi_rf_dx: Vec<f64>,
    eta_rf: Vec<f64>,
    eta_rf_dx: Vec<f64>,
    alpha_rf: Vec<f64>,
    alpha_rf_dx: Vec<f64>,
    ec_rf: Vec<f64>,
    ec_rf_dx: Vec<f64>,
    slope_rf: Vec<f64>,
    slope_rf_dx: Vec<f64>,

    beta_om: Vec<f64>,
    beta_om_dx: Vec<f64>,
    eta_om: Vec<f64>,
    eta_om_dx: Vec<f64>,
    alpha_om: Vec<f64>,
    alpha_om_dx: Vec<f64>,
    ec_om: Vec<f64>,
    ec_om_dx: Vec<f64>,
    slope_om: Vec<f64>,
    slope_om_dx: Vec<f64>,

    mu_t: Vec<f64>,
    mu_gt: Vec<f64>,
    grad_mu_gt: Vec<f64>,
    grad_sigma: Vec<f64>,
    grad_mu_t: Vec<f64>,
    grad_knot: Vec<f64>,
    grad_gamma: Vec<f64>,
    grad_xi_c: Vec<f64>,
    grad_gamma_n: Vec<f64>,
    grad_xi_n: Vec<f64>,
    sum_gc: Vec<f64>,
    sum_gn: Vec<f64>,

    w_buf: Vec<f64>,
    dw_buf: Vec<f64>,
    sc_h: Vec<f64>,
    sc_dec: Vec<f64>,
    sc_dsl: Vec<f64>,

    media_caches: Vec<RoiChannelCache>,
    rf_caches: Vec<RoiChannelCache>,
    organic_caches: Vec<OrganicChannelCache>,
    z_g_buf: Vec<f64>,
    grad_beta_g: Vec<f64>,
    grad_m_sum_g: Vec<f64>,
}

thread_local! {
    static EVAL_SCRATCH: RefCell<EvalScratch> = RefCell::new(EvalScratch::default());
}

impl LogPosteriorBackend for CpuF64Backend {
    fn dim(&self) -> usize {
        self.layout.total_dim
    }

    fn logp_and_grad(&self, position: &[f64], grad: &mut [f64]) -> Result<f64, BackendError> {
        let l = &self.layout;
        if position.len() != l.total_dim || grad.len() != l.total_dim {
            return Err(BackendError::DimensionMismatch {
                expected: l.total_dim,
                actual: position.len().min(grad.len()),
            });
        }
        grad.fill(0.0);

        EVAL_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            self.logp_and_grad_with_scratch(position, grad, &mut s)
        })
    }
}

impl CpuF64Backend {
    fn logp_and_grad_with_scratch(
        &self,
        position: &[f64],
        grad: &mut [f64],
        s: &mut EvalScratch,
    ) -> Result<f64, BackendError> {
        let l = &self.layout;
        let g = l.n_geos;
        let t = l.n_times;
        let gt = g * t;
        let m = l.n_media;
        let c = l.n_controls;
        let r = l.n_rf;
        let o = l.n_organic;
        let n = l.n_non_media;
        let sigma_len = l.sigma.len();
        let prior = &self.spec.prior;
        let std_normal = Distribution::Normal {
            loc: 0.0,
            scale: 1.0,
        };

        let mut logp = 0.0;

        // 1. 事前分布評価（基本パラメータ）
        s.tau_g.resize(g, 0.0);
        s.tau_dx.resize(g, 0.0);
        s.tau_pos_map.resize(g, None);
        s.tau_g[self.baseline_geo] = 0.0;
        s.tau_dx[self.baseline_geo] = 0.0;
        s.tau_pos_map[self.baseline_geo] = None;
        let mut excl_idx = 0usize;
        for gi in 0..g {
            if gi == self.baseline_geo {
                continue;
            }
            let p_idx = l.tau_g_excl_baseline.start + excl_idx;
            let ev = eval_prior_unconstrained(position[p_idx], prior.tau_g_excl_baseline);
            s.tau_g[gi] = ev.value;
            s.tau_dx[gi] = ev.dx_du;
            s.tau_pos_map[gi] = Some(p_idx);
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;
            excl_idx += 1;
        }

        s.knot_vals.resize(l.n_knots, 0.0);
        s.knot_dx.resize(l.n_knots, 0.0);
        for k in 0..l.n_knots {
            let p_idx = l.knot_values.start + k;
            let ev = eval_prior_unconstrained(position[p_idx], prior.knot_values);
            s.knot_vals[k] = ev.value;
            s.knot_dx[k] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;
        }

        s.gamma_c.resize(c, 0.0);
        s.gamma_dx.resize(c, 0.0);
        s.xi_c.resize(c, 0.0);
        s.xi_c_dx.resize(c, 0.0);
        for ci in 0..c {
            let p_idx = l.gamma_c.start + ci;
            let ev = eval_prior_unconstrained(position[p_idx], prior.gamma_c);
            s.gamma_c[ci] = ev.value;
            s.gamma_dx[ci] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;

            if g > 1 {
                let x_idx = l.xi_c.start + ci;
                let ev_x = eval_prior_unconstrained(position[x_idx], prior.xi_c);
                s.xi_c[ci] = ev_x.value;
                s.xi_c_dx[ci] = ev_x.dx_du;
                logp += ev_x.logp_plus_logjac;
                grad[x_idx] += ev_x.d_logp_du;
            } else {
                s.xi_c[ci] = 0.0;
                s.xi_c_dx[ci] = 0.0;
            }
        }
        s.gamma_gc.resize(g * c, 0.0);
        if c > 0 {
            for gi in 0..g {
                for ci in 0..c {
                    if g > 1 {
                        let z_idx = l.z_gc.start + gi * c + ci;
                        let z = position[z_idx];
                        let ev_z = eval_prior_unconstrained(z, std_normal);
                        logp += ev_z.logp_plus_logjac;
                        grad[z_idx] += ev_z.d_logp_du;
                        s.gamma_gc[gi * c + ci] = s.gamma_c[ci] + s.xi_c[ci] * z;
                    } else {
                        s.gamma_gc[gi * c + ci] = s.gamma_c[ci];
                    }
                }
            }
        }

        s.gamma_n.resize(n, 0.0);
        s.gamma_n_dx.resize(n, 0.0);
        s.xi_n.resize(n, 0.0);
        s.xi_n_dx.resize(n, 0.0);
        for ni in 0..n {
            let p_idx = l.gamma_n.start + ni;
            let ev = eval_prior_unconstrained(position[p_idx], prior.gamma_n);
            s.gamma_n[ni] = ev.value;
            s.gamma_n_dx[ni] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;

            if g > 1 {
                let x_idx = l.xi_n.start + ni;
                let ev_x = eval_prior_unconstrained(position[x_idx], prior.xi_n);
                s.xi_n[ni] = ev_x.value;
                s.xi_n_dx[ni] = ev_x.dx_du;
                logp += ev_x.logp_plus_logjac;
                grad[x_idx] += ev_x.d_logp_du;
            } else {
                s.xi_n[ni] = 0.0;
                s.xi_n_dx[ni] = 0.0;
            }
        }
        s.gamma_gn.resize(g * n, 0.0);
        if n > 0 {
            for gi in 0..g {
                for ni in 0..n {
                    if g > 1 {
                        let z_idx = l.z_gn.start + gi * n + ni;
                        let z = position[z_idx];
                        let ev_z = eval_prior_unconstrained(z, std_normal);
                        logp += ev_z.logp_plus_logjac;
                        grad[z_idx] += ev_z.d_logp_du;
                        s.gamma_gn[gi * n + ni] = s.gamma_n[ni] + s.xi_n[ni] * z;
                    } else {
                        s.gamma_gn[gi * n + ni] = s.gamma_n[ni];
                    }
                }
            }
        }

        s.sigma_vals.resize(sigma_len, 0.0);
        s.sigma_dx.resize(sigma_len, 0.0);
        for si in 0..sigma_len {
            let p_idx = l.sigma.start + si;
            let ev = eval_prior_unconstrained(position[p_idx], prior.sigma);
            s.sigma_vals[si] = ev.value;
            s.sigma_dx[si] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;
        }

        // 通常メディア事前分布
        s.roi_m.resize(m, 0.0);
        s.roi_dx.resize(m, 0.0);
        s.eta_m.resize(m, 0.0);
        s.eta_dx.resize(m, 0.0);
        s.alpha_m.resize(m, 0.0);
        s.alpha_dx.resize(m, 0.0);
        s.ec_m.resize(m, 0.0);
        s.ec_dx.resize(m, 0.0);
        s.slope_m.resize(m, 0.0);
        s.slope_dx.resize(m, 0.0);
        let slope_m_fixed = prior.slope_m.is_all_deterministic();

        for mi in 0..m {
            let head_dist = match self.spec.media_prior_type {
                PriorType::Roi => prior.roi_m.at(mi),
                PriorType::Coefficient => prior.beta_m.at(mi),
            };
            let ev = eval_prior_unconstrained(position[l.roi_m.start + mi], head_dist);
            s.roi_m[mi] = ev.value;
            s.roi_dx[mi] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.roi_m.start + mi] += ev.d_logp_du;

            if g > 1 {
                let ev = eval_prior_unconstrained(position[l.eta_m.start + mi], prior.eta_m.at(mi));
                s.eta_m[mi] = ev.value;
                s.eta_dx[mi] = ev.dx_du;
                logp += ev.logp_plus_logjac;
                grad[l.eta_m.start + mi] += ev.d_logp_du;
            } else {
                s.eta_m[mi] = 0.0;
                s.eta_dx[mi] = 0.0;
            }
            let ev = eval_prior_unconstrained(position[l.alpha_m.start + mi], prior.alpha_m.at(mi));
            s.alpha_m[mi] = ev.value;
            s.alpha_dx[mi] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.alpha_m.start + mi] += ev.d_logp_du;

            let ev = eval_prior_unconstrained(position[l.ec_m.start + mi], prior.ec_m.at(mi));
            s.ec_m[mi] = ev.value;
            s.ec_dx[mi] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.ec_m.start + mi] += ev.d_logp_du;

            match prior.slope_m.at(mi) {
                Distribution::Deterministic { value } => {
                    s.slope_m[mi] = value;
                    s.slope_dx[mi] = 0.0;
                }
                dist => {
                    let ev = eval_prior_unconstrained(position[l.slope_m.start + mi], dist);
                    s.slope_m[mi] = ev.value;
                    s.slope_dx[mi] = ev.dx_du;
                    logp += ev.logp_plus_logjac;
                    grad[l.slope_m.start + mi] += ev.d_logp_du;
                }
            }
        }
        if g > 1 {
            for idx in 0..(g * m) {
                let p_idx = l.z_gm.start + idx;
                let ev = eval_prior_unconstrained(position[p_idx], std_normal);
                logp += ev.logp_plus_logjac;
                grad[p_idx] += ev.d_logp_du;
            }
        }

        // R&F 事前分布
        s.roi_rf.resize(r, 0.0);
        s.roi_rf_dx.resize(r, 0.0);
        s.eta_rf.resize(r, 0.0);
        s.eta_rf_dx.resize(r, 0.0);
        s.alpha_rf.resize(r, 0.0);
        s.alpha_rf_dx.resize(r, 0.0);
        s.ec_rf.resize(r, 0.0);
        s.ec_rf_dx.resize(r, 0.0);
        s.slope_rf.resize(r, 0.0);
        s.slope_rf_dx.resize(r, 0.0);
        let slope_rf_fixed = prior.slope_rf.is_all_deterministic();

        for ri in 0..r {
            let head_dist = match self.spec.rf_prior_type {
                PriorType::Roi => prior.roi_rf.at(ri),
                PriorType::Coefficient => prior.beta_rf.at(ri),
            };
            let ev = eval_prior_unconstrained(position[l.roi_rf.start + ri], head_dist);
            s.roi_rf[ri] = ev.value;
            s.roi_rf_dx[ri] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.roi_rf.start + ri] += ev.d_logp_du;

            if g > 1 {
                let ev =
                    eval_prior_unconstrained(position[l.eta_rf.start + ri], prior.eta_rf.at(ri));
                s.eta_rf[ri] = ev.value;
                s.eta_rf_dx[ri] = ev.dx_du;
                logp += ev.logp_plus_logjac;
                grad[l.eta_rf.start + ri] += ev.d_logp_du;
            } else {
                s.eta_rf[ri] = 0.0;
                s.eta_rf_dx[ri] = 0.0;
            }
            let ev =
                eval_prior_unconstrained(position[l.alpha_rf.start + ri], prior.alpha_rf.at(ri));
            s.alpha_rf[ri] = ev.value;
            s.alpha_rf_dx[ri] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.alpha_rf.start + ri] += ev.d_logp_du;

            let ev = eval_prior_unconstrained(position[l.ec_rf.start + ri], prior.ec_rf.at(ri));
            s.ec_rf[ri] = ev.value;
            s.ec_rf_dx[ri] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.ec_rf.start + ri] += ev.d_logp_du;

            match prior.slope_rf.at(ri) {
                Distribution::Deterministic { value } => {
                    s.slope_rf[ri] = value;
                    s.slope_rf_dx[ri] = 0.0;
                }
                dist => {
                    let ev = eval_prior_unconstrained(position[l.slope_rf.start + ri], dist);
                    s.slope_rf[ri] = ev.value;
                    s.slope_rf_dx[ri] = ev.dx_du;
                    logp += ev.logp_plus_logjac;
                    grad[l.slope_rf.start + ri] += ev.d_logp_du;
                }
            }
        }
        if g > 1 {
            for idx in 0..(g * r) {
                let p_idx = l.z_grf.start + idx;
                let ev = eval_prior_unconstrained(position[p_idx], std_normal);
                logp += ev.logp_plus_logjac;
                grad[p_idx] += ev.d_logp_du;
            }
        }

        // オーガニック媒体事前分布
        s.beta_om.resize(o, 0.0);
        s.beta_om_dx.resize(o, 0.0);
        s.eta_om.resize(o, 0.0);
        s.eta_om_dx.resize(o, 0.0);
        s.alpha_om.resize(o, 0.0);
        s.alpha_om_dx.resize(o, 0.0);
        s.ec_om.resize(o, 0.0);
        s.ec_om_dx.resize(o, 0.0);
        s.slope_om.resize(o, 0.0);
        s.slope_om_dx.resize(o, 0.0);
        let slope_om_fixed = prior.slope_om.is_all_deterministic();

        for oi in 0..o {
            let ev = eval_prior_unconstrained(position[l.beta_om.start + oi], prior.beta_om.at(oi));
            s.beta_om[oi] = ev.value;
            s.beta_om_dx[oi] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.beta_om.start + oi] += ev.d_logp_du;

            if g > 1 {
                let ev =
                    eval_prior_unconstrained(position[l.eta_om.start + oi], prior.eta_om.at(oi));
                s.eta_om[oi] = ev.value;
                s.eta_om_dx[oi] = ev.dx_du;
                logp += ev.logp_plus_logjac;
                grad[l.eta_om.start + oi] += ev.d_logp_du;
            } else {
                s.eta_om[oi] = 0.0;
                s.eta_om_dx[oi] = 0.0;
            }
            let ev =
                eval_prior_unconstrained(position[l.alpha_om.start + oi], prior.alpha_om.at(oi));
            s.alpha_om[oi] = ev.value;
            s.alpha_om_dx[oi] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.alpha_om.start + oi] += ev.d_logp_du;

            let ev = eval_prior_unconstrained(position[l.ec_om.start + oi], prior.ec_om.at(oi));
            s.ec_om[oi] = ev.value;
            s.ec_om_dx[oi] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[l.ec_om.start + oi] += ev.d_logp_du;

            match prior.slope_om.at(oi) {
                Distribution::Deterministic { value } => {
                    s.slope_om[oi] = value;
                    s.slope_om_dx[oi] = 0.0;
                }
                dist => {
                    let ev = eval_prior_unconstrained(position[l.slope_om.start + oi], dist);
                    s.slope_om[oi] = ev.value;
                    s.slope_om_dx[oi] = ev.dx_du;
                    logp += ev.logp_plus_logjac;
                    grad[l.slope_om.start + oi] += ev.d_logp_du;
                }
            }
        }
        if g > 1 {
            for idx in 0..(g * o) {
                let p_idx = l.z_gom.start + idx;
                let ev = eval_prior_unconstrained(position[p_idx], std_normal);
                logp += ev.logp_plus_logjac;
                grad[p_idx] += ev.d_logp_du;
            }
        }

        // 2. 期待値 mu_{g,t} の順伝播（切片 + 統制変数 + 非メディア施策）
        s.mu_t.resize(t, 0.0);
        self.knot_basis.interpolate_into(&s.knot_vals, &mut s.mu_t);
        s.mu_gt.resize(gt, 0.0);
        for gi in 0..g {
            let tau_gi = s.tau_g[gi];
            let gc_base = gi * c;
            let gn_base = gi * n;
            for ti in 0..t {
                let idx = gi * t + ti;
                let mut val = tau_gi + s.mu_t[ti];
                if c > 0 {
                    let base = idx * c;
                    for ci in 0..c {
                        val += s.gamma_gc[gc_base + ci] * self.controls_scaled[base + ci];
                    }
                }
                if n > 0 {
                    let base = idx * n;
                    for ni in 0..n {
                        val += s.gamma_gn[gn_base + ni] * self.non_media_scaled[base + ni];
                    }
                }
                s.mu_gt[idx] = val;
            }
        }

        // 1D 変換用スクラッチ領域を最大時系列長に合わせる
        let max_tm = [
            self.media_series
                .first()
                .and_then(|gv| gv.first())
                .map_or(0, Vec::len),
            self.reach_series
                .first()
                .and_then(|gv| gv.first())
                .map_or(0, Vec::len),
            self.organic_series
                .first()
                .and_then(|gv| gv.first())
                .map_or(0, Vec::len),
        ]
        .into_iter()
        .max()
        .unwrap_or(t)
        .max(t);
        let lag_len = self.spec.max_lag + 1;
        if s.w_buf.len() < lag_len {
            s.w_buf.resize(lag_len, 0.0);
            s.dw_buf.resize(lag_len, 0.0);
        }
        if s.sc_h.len() < max_tm {
            s.sc_h.resize(max_tm, 0.0);
            s.sc_dec.resize(max_tm, 0.0);
            s.sc_dsl.resize(max_tm, 0.0);
        }
        s.z_g_buf.resize(g, 0.0);

        // 通常メディア順伝播（チャネル単位で重みを 1 回計算し、融合ゼロアロケーション変換を使用）
        let need_slope_grad_m = !slope_m_fixed;
        s.media_caches.resize_with(m, RoiChannelCache::default);
        for mi in 0..m {
            adstock_weights_and_grad_into(
                s.alpha_m[mi],
                self.spec.max_lag,
                self.spec.adstock_decay_type,
                &mut s.w_buf,
                &mut s.dw_buf,
            );
            let cache = &mut s.media_caches[mi];
            cache.resize(g, gt, need_slope_grad_m);

            for gi in 0..g {
                let row_start = gi * t;
                let row_end = row_start + t;
                let dsl_slice = if need_slope_grad_m {
                    &mut cache.dh_dslope_gt[row_start..row_end]
                } else {
                    &mut []
                };
                transform_media_1d_into(
                    &self.media_series[mi][gi],
                    t,
                    &s.w_buf,
                    &s.dw_buf,
                    s.ec_m[mi],
                    s.slope_m[mi],
                    self.spec.max_lag,
                    self.spec.hill_before_adstock,
                    need_slope_grad_m,
                    &mut cache.h_gt[row_start..row_end],
                    &mut cache.dh_dalpha_gt[row_start..row_end],
                    &mut cache.dh_dec_gt[row_start..row_end],
                    dsl_slice,
                    &mut s.sc_h,
                    &mut s.sc_dec,
                    &mut s.sc_dsl,
                );
                let mut s_g = 0.0;
                for ti in 0..t {
                    let idx = row_start + ti;
                    s_g += self.revenue_scale_gt[idx] * cache.h_gt[idx];
                }
                cache.m_sum_g[gi] = s_g;
                s.z_g_buf[gi] = if g > 1 {
                    position[l.z_gm.start + gi * m + mi]
                } else {
                    0.0
                };
            }
            populate_paid_channel_cache(
                cache,
                s.roi_m[mi],
                self.total_cost_m[mi],
                s.eta_m[mi],
                &s.z_g_buf,
                self.spec.media_effects_dist,
                self.spec.media_prior_type,
            )?;
            for gi in 0..g {
                let bg = cache.beta_g[gi];
                let row_start = gi * t;
                for ti in 0..t {
                    let idx = row_start + ti;
                    s.mu_gt[idx] += bg * cache.h_gt[idx];
                }
            }
        }

        // R&F チャネル順伝播（チャネル単位の重み再利用 + ゼロアロケーション変換）
        let need_slope_grad_rf = !slope_rf_fixed;
        s.rf_caches.resize_with(r, RoiChannelCache::default);
        for ri in 0..r {
            adstock_weights_and_grad_into(
                s.alpha_rf[ri],
                self.spec.max_lag,
                self.spec.adstock_decay_type,
                &mut s.w_buf,
                &mut s.dw_buf,
            );
            let cache = &mut s.rf_caches[ri];
            cache.resize(g, gt, need_slope_grad_rf);

            for gi in 0..g {
                let row_start = gi * t;
                let row_end = row_start + t;
                let dsl_slice = if need_slope_grad_rf {
                    &mut cache.dh_dslope_gt[row_start..row_end]
                } else {
                    &mut []
                };
                transform_rf_1d_into(
                    &self.reach_series[ri][gi],
                    &self.freq_series[ri][gi],
                    t,
                    &s.w_buf,
                    &s.dw_buf,
                    s.ec_rf[ri],
                    s.slope_rf[ri],
                    self.spec.max_lag,
                    need_slope_grad_rf,
                    &mut cache.h_gt[row_start..row_end],
                    &mut cache.dh_dalpha_gt[row_start..row_end],
                    &mut cache.dh_dec_gt[row_start..row_end],
                    dsl_slice,
                    &mut s.sc_h,
                    &mut s.sc_dec,
                    &mut s.sc_dsl,
                );
                let mut s_g = 0.0;
                for ti in 0..t {
                    let idx = row_start + ti;
                    s_g += self.revenue_scale_gt[idx] * cache.h_gt[idx];
                }
                cache.m_sum_g[gi] = s_g;
                s.z_g_buf[gi] = if g > 1 {
                    position[l.z_grf.start + gi * r + ri]
                } else {
                    0.0
                };
            }
            populate_paid_channel_cache(
                cache,
                s.roi_rf[ri],
                self.total_cost_rf[ri],
                s.eta_rf[ri],
                &s.z_g_buf,
                self.spec.media_effects_dist,
                self.spec.rf_prior_type,
            )?;
            for gi in 0..g {
                let bg = cache.beta_g[gi];
                let row_start = gi * t;
                for ti in 0..t {
                    let idx = row_start + ti;
                    s.mu_gt[idx] += bg * cache.h_gt[idx];
                }
            }
        }

        // オーガニック媒体順伝播（チャネル単位の重み再利用 + ゼロアロケーション変換）
        let need_slope_grad_om = !slope_om_fixed;
        s.organic_caches
            .resize_with(o, OrganicChannelCache::default);
        for oi in 0..o {
            adstock_weights_and_grad_into(
                s.alpha_om[oi],
                self.spec.max_lag,
                self.spec.adstock_decay_type,
                &mut s.w_buf,
                &mut s.dw_buf,
            );
            let cache = &mut s.organic_caches[oi];
            cache.resize(g, gt, need_slope_grad_om);

            for gi in 0..g {
                let row_start = gi * t;
                let row_end = row_start + t;
                let dsl_slice = if need_slope_grad_om {
                    &mut cache.dh_dslope_gt[row_start..row_end]
                } else {
                    &mut []
                };
                transform_media_1d_into(
                    &self.organic_series[oi][gi],
                    t,
                    &s.w_buf,
                    &s.dw_buf,
                    s.ec_om[oi],
                    s.slope_om[oi],
                    self.spec.max_lag,
                    self.spec.hill_before_adstock,
                    need_slope_grad_om,
                    &mut cache.h_gt[row_start..row_end],
                    &mut cache.dh_dalpha_gt[row_start..row_end],
                    &mut cache.dh_dec_gt[row_start..row_end],
                    dsl_slice,
                    &mut s.sc_h,
                    &mut s.sc_dec,
                    &mut s.sc_dsl,
                );
                let z = if g > 1 {
                    position[l.z_gom.start + gi * o + oi]
                } else {
                    0.0
                };
                let (w, bg) = match self.spec.media_effects_dist {
                    MediaEffectsDist::LogNormal => {
                        let w = (s.eta_om[oi] * z).exp();
                        (w, s.beta_om[oi] * w)
                    }
                    MediaEffectsDist::Normal => (1.0, s.beta_om[oi] + s.eta_om[oi] * z),
                };
                cache.w_g[gi] = w;
                cache.beta_g[gi] = bg;
                for ti in 0..t {
                    let idx = row_start + ti;
                    s.mu_gt[idx] += bg * cache.h_gt[idx];
                }
            }
        }

        // 3. 正規対数尤度
        s.grad_mu_gt.resize(gt, 0.0);
        s.grad_sigma.resize(sigma_len, 0.0);
        s.grad_sigma.fill(0.0);
        for gi in 0..g {
            let si = if self.spec.unique_sigma_for_each_geo {
                gi
            } else {
                0
            };
            let sig = s.sigma_vals[si];
            if sig <= 0.0 || !sig.is_finite() {
                return Err(BackendError::NumericalError(
                    "sigma が非正または非有限です".into(),
                ));
            }
            let inv_sig = 1.0 / sig;
            let inv_var = inv_sig * inv_sig;
            let log_sig = sig.ln();

            for ti in 0..t {
                let idx = gi * t + ti;
                if let Some(ref mask) = self.holdout_mask
                    && mask[idx]
                {
                    s.grad_mu_gt[idx] = 0.0;
                    continue;
                }
                let resid = self.kpi_scaled[idx] - s.mu_gt[idx];
                logp += -log_sig - 0.5 * resid * resid * inv_var;
                s.grad_mu_gt[idx] = resid * inv_var;
                s.grad_sigma[si] += -inv_sig + resid * resid * inv_var * inv_sig;
            }
        }

        if !logp.is_finite() {
            return Err(BackendError::NumericalError(
                "対数事後確率が非有限になりました".into(),
            ));
        }

        // 4. 逆伝播
        for si in 0..sigma_len {
            grad[l.sigma.start + si] += s.grad_sigma[si] * s.sigma_dx[si];
        }

        s.grad_mu_t.resize(t, 0.0);
        s.grad_mu_t.fill(0.0);
        s.grad_gamma.resize(c, 0.0);
        s.grad_gamma.fill(0.0);
        s.grad_xi_c.resize(c, 0.0);
        s.grad_xi_c.fill(0.0);
        s.grad_gamma_n.resize(n, 0.0);
        s.grad_gamma_n.fill(0.0);
        s.grad_xi_n.resize(n, 0.0);
        s.grad_xi_n.fill(0.0);
        s.sum_gc.resize(c, 0.0);
        s.sum_gn.resize(n, 0.0);

        for gi in 0..g {
            let mut sum_tau = 0.0;
            s.sum_gc.fill(0.0);
            s.sum_gn.fill(0.0);
            for ti in 0..t {
                let idx = gi * t + ti;
                let g_gt = s.grad_mu_gt[idx];
                sum_tau += g_gt;
                s.grad_mu_t[ti] += g_gt;
                if c > 0 {
                    let base = idx * c;
                    for ci in 0..c {
                        s.sum_gc[ci] += g_gt * self.controls_scaled[base + ci];
                    }
                }
                if n > 0 {
                    let base = idx * n;
                    for ni in 0..n {
                        s.sum_gn[ni] += g_gt * self.non_media_scaled[base + ni];
                    }
                }
            }
            if let Some(p_idx) = s.tau_pos_map[gi] {
                grad[p_idx] += sum_tau * s.tau_dx[gi];
            }
            for ci in 0..c {
                s.grad_gamma[ci] += s.sum_gc[ci];
                if g > 1 {
                    let z_idx = l.z_gc.start + gi * c + ci;
                    s.grad_xi_c[ci] += s.sum_gc[ci] * position[z_idx];
                    grad[z_idx] += s.sum_gc[ci] * s.xi_c[ci];
                }
            }
            for ni in 0..n {
                s.grad_gamma_n[ni] += s.sum_gn[ni];
                if g > 1 {
                    let z_idx = l.z_gn.start + gi * n + ni;
                    s.grad_xi_n[ni] += s.sum_gn[ni] * position[z_idx];
                    grad[z_idx] += s.sum_gn[ni] * s.xi_n[ni];
                }
            }
        }

        s.grad_knot.resize(l.n_knots, 0.0);
        s.grad_knot.fill(0.0);
        self.knot_basis.backprop_add(&s.grad_mu_t, &mut s.grad_knot);
        for k in 0..l.n_knots {
            grad[l.knot_values.start + k] += s.grad_knot[k] * s.knot_dx[k];
        }
        for ci in 0..c {
            grad[l.gamma_c.start + ci] += s.grad_gamma[ci] * s.gamma_dx[ci];
            if g > 1 {
                grad[l.xi_c.start + ci] += s.grad_xi_c[ci] * s.xi_c_dx[ci];
            }
        }
        for ni in 0..n {
            grad[l.gamma_n.start + ni] += s.grad_gamma_n[ni] * s.gamma_n_dx[ni];
            if g > 1 {
                grad[l.xi_n.start + ni] += s.grad_xi_n[ni] * s.xi_n_dx[ni];
            }
        }

        s.grad_beta_g.resize(g, 0.0);
        s.grad_m_sum_g.resize(g, 0.0);

        // 通常メディア逆伝播
        for (mi, ch) in s.media_caches.iter().enumerate() {
            backprop_paid_channel(
                ch,
                g,
                t,
                m,
                mi,
                s.roi_m[mi],
                s.roi_dx[mi],
                self.total_cost_m[mi],
                s.eta_m[mi],
                s.eta_dx[mi],
                s.alpha_dx[mi],
                s.ec_dx[mi],
                s.slope_dx[mi],
                slope_m_fixed,
                l.roi_m.start + mi,
                if g > 1 {
                    Some(l.eta_m.start + mi)
                } else {
                    None
                },
                l.alpha_m.start + mi,
                l.ec_m.start + mi,
                if slope_m_fixed {
                    None
                } else {
                    Some(l.slope_m.start + mi)
                },
                if g > 1 { Some(l.z_gm.start) } else { None },
                self.spec.media_effects_dist,
                self.spec.media_prior_type,
                &self.revenue_scale_gt,
                &s.grad_mu_gt,
                position,
                grad,
                &mut s.grad_beta_g,
                &mut s.grad_m_sum_g,
            );
        }

        // R&F チャネル逆伝播
        for (ri, ch) in s.rf_caches.iter().enumerate() {
            backprop_paid_channel(
                ch,
                g,
                t,
                r,
                ri,
                s.roi_rf[ri],
                s.roi_rf_dx[ri],
                self.total_cost_rf[ri],
                s.eta_rf[ri],
                s.eta_rf_dx[ri],
                s.alpha_rf_dx[ri],
                s.ec_rf_dx[ri],
                s.slope_rf_dx[ri],
                slope_rf_fixed,
                l.roi_rf.start + ri,
                if g > 1 {
                    Some(l.eta_rf.start + ri)
                } else {
                    None
                },
                l.alpha_rf.start + ri,
                l.ec_rf.start + ri,
                if slope_rf_fixed {
                    None
                } else {
                    Some(l.slope_rf.start + ri)
                },
                if g > 1 { Some(l.z_grf.start) } else { None },
                self.spec.media_effects_dist,
                self.spec.rf_prior_type,
                &self.revenue_scale_gt,
                &s.grad_mu_gt,
                position,
                grad,
                &mut s.grad_beta_g,
                &mut s.grad_m_sum_g,
            );
        }

        // オーガニック媒体逆伝播
        for (oi, ch) in s.organic_caches.iter().enumerate() {
            let mut g_beta = 0.0;
            let mut g_eta = 0.0;
            let mut g_alpha = 0.0;
            let mut g_ec = 0.0;
            let mut g_slope = 0.0;

            for gi in 0..g {
                let mut grad_bg = 0.0;
                let bg = ch.beta_g[gi];
                for ti in 0..t {
                    let idx = gi * t + ti;
                    let g_gt = s.grad_mu_gt[idx];
                    grad_bg += g_gt * ch.h_gt[idx];
                    let d_h = g_gt * bg;
                    g_alpha += d_h * ch.dh_dalpha_gt[idx];
                    g_ec += d_h * ch.dh_dec_gt[idx];
                    if !slope_om_fixed {
                        g_slope += d_h * ch.dh_dslope_gt[idx];
                    }
                }
                match self.spec.media_effects_dist {
                    MediaEffectsDist::LogNormal => {
                        g_beta += grad_bg * ch.w_g[gi];
                        if g > 1 {
                            let z_idx = l.z_gom.start + gi * o + oi;
                            let z = position[z_idx];
                            let d_log_w = grad_bg * bg;
                            g_eta += d_log_w * z;
                            grad[z_idx] += d_log_w * s.eta_om[oi];
                        }
                    }
                    MediaEffectsDist::Normal => {
                        g_beta += grad_bg;
                        if g > 1 {
                            let z_idx = l.z_gom.start + gi * o + oi;
                            let z = position[z_idx];
                            g_eta += grad_bg * z;
                            grad[z_idx] += grad_bg * s.eta_om[oi];
                        }
                    }
                }
            }

            grad[l.beta_om.start + oi] += g_beta * s.beta_om_dx[oi];
            if g > 1 {
                grad[l.eta_om.start + oi] += g_eta * s.eta_om_dx[oi];
            }
            grad[l.alpha_om.start + oi] += g_alpha * s.alpha_om_dx[oi];
            grad[l.ec_om.start + oi] += g_ec * s.ec_om_dx[oi];
            if !slope_om_fixed {
                grad[l.slope_om.start + oi] += g_slope * s.slope_om_dx[oi];
            }
        }

        if grad.iter().any(|v| !v.is_finite()) {
            return Err(BackendError::NumericalError(
                "勾配に非有限値が含まれています".into(),
            ));
        }

        Ok(logp)
    }
}

#[allow(clippy::too_many_arguments)]
fn populate_paid_channel_cache(
    cache: &mut RoiChannelCache,
    head_param: f64,
    total_cost: f64,
    eta: f64,
    z_g: &[f64],
    dist: MediaEffectsDist,
    prior_type: PriorType,
) -> Result<(), BackendError> {
    let g = cache.m_sum_g.len();
    cache.denom = 1.0;

    match prior_type {
        PriorType::Roi => {
            let target_inc = head_param * total_cost;
            match dist {
                MediaEffectsDist::LogNormal => {
                    let mut d = 0.0;
                    for gi in 0..g {
                        let w = (eta * z_g[gi]).exp();
                        cache.w_g[gi] = w;
                        d += w * cache.m_sum_g[gi];
                    }
                    if d <= 0.0 || !d.is_finite() {
                        return Err(BackendError::NumericalError(
                            "ROI 再パラメータ化の分母が非正または非有限です".into(),
                        ));
                    }
                    cache.denom = d;
                    let ratio = target_inc / d;
                    for gi in 0..g {
                        cache.beta_g[gi] = ratio * cache.w_g[gi];
                    }
                }
                MediaEffectsDist::Normal => {
                    let mut d = 0.0;
                    let mut z_m_sum = 0.0;
                    for gi in 0..g {
                        d += cache.m_sum_g[gi];
                        z_m_sum += z_g[gi] * cache.m_sum_g[gi];
                    }
                    if d <= 0.0 || !d.is_finite() {
                        return Err(BackendError::NumericalError(
                            "ROI 再パラメータ化の分母が非正または非有限です".into(),
                        ));
                    }
                    cache.denom = d;
                    let bm = (target_inc - eta * z_m_sum) / d;
                    for gi in 0..g {
                        cache.beta_g[gi] = bm + eta * z_g[gi];
                    }
                }
            }
        }
        PriorType::Coefficient => match dist {
            MediaEffectsDist::LogNormal => {
                for gi in 0..g {
                    let w = (eta * z_g[gi]).exp();
                    cache.w_g[gi] = w;
                    cache.beta_g[gi] = head_param * w;
                }
            }
            MediaEffectsDist::Normal => {
                for gi in 0..g {
                    cache.beta_g[gi] = head_param + eta * z_g[gi];
                }
            }
        },
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn backprop_paid_channel(
    ch: &RoiChannelCache,
    g: usize,
    t: usize,
    n_ch: usize,
    ch_idx: usize,
    head_param: f64,
    head_dx: f64,
    total_cost: f64,
    eta: f64,
    eta_dx: f64,
    alpha_dx: f64,
    ec_dx: f64,
    slope_dx: f64,
    slope_fixed: bool,
    head_pos: usize,
    eta_pos: Option<usize>,
    alpha_pos: usize,
    ec_pos: usize,
    slope_pos: Option<usize>,
    z_base: Option<usize>,
    dist: MediaEffectsDist,
    prior_type: PriorType,
    revenue_scale_gt: &[f64],
    grad_mu_gt: &[f64],
    position: &[f64],
    grad: &mut [f64],
    grad_beta_g: &mut [f64],
    grad_m_sum_g: &mut [f64],
) {
    for gi in 0..g {
        let mut acc = 0.0;
        for ti in 0..t {
            let idx = gi * t + ti;
            acc += grad_mu_gt[idx] * ch.h_gt[idx];
        }
        grad_beta_g[gi] = acc;
    }

    grad_m_sum_g[..g].fill(0.0);
    let mut grad_head = 0.0;
    let mut grad_eta = 0.0;

    match prior_type {
        PriorType::Roi => match dist {
            MediaEffectsDist::LogNormal => {
                let s_beta: f64 = (0..g).map(|gi| grad_beta_g[gi] * ch.beta_g[gi]).sum();
                grad_head = s_beta / head_param;
                let grad_denom = -s_beta / ch.denom;

                for gi in 0..g {
                    grad_m_sum_g[gi] = grad_denom * ch.w_g[gi];
                    if let Some(zb) = z_base {
                        let z_idx = zb + gi * n_ch + ch_idx;
                        let z = position[z_idx];
                        let d_log_w = grad_beta_g[gi] * ch.beta_g[gi]
                            + grad_denom * ch.w_g[gi] * ch.m_sum_g[gi];
                        grad_eta += d_log_w * z;
                        grad[z_idx] += d_log_w * eta;
                    }
                }
            }
            MediaEffectsDist::Normal => {
                let grad_bm: f64 = grad_beta_g[..g].iter().sum();
                grad_head = grad_bm * (total_cost / ch.denom);

                let bm = ch.beta_g[0]
                    - match z_base {
                        Some(zb) => eta * position[zb + ch_idx],
                        None => 0.0,
                    };
                let grad_denom = -grad_bm * bm / ch.denom;

                for gi in 0..g {
                    let z = match z_base {
                        Some(zb) => position[zb + gi * n_ch + ch_idx],
                        None => 0.0,
                    };
                    grad_m_sum_g[gi] = grad_denom - grad_bm * eta * z / ch.denom;
                    if let Some(zb) = z_base {
                        let z_idx = zb + gi * n_ch + ch_idx;
                        grad_eta += grad_beta_g[gi] * z - grad_bm * (z * ch.m_sum_g[gi]) / ch.denom;
                        grad[z_idx] +=
                            grad_beta_g[gi] * eta - grad_bm * (eta * ch.m_sum_g[gi]) / ch.denom;
                    }
                }
            }
        },
        PriorType::Coefficient => match dist {
            MediaEffectsDist::LogNormal => {
                for gi in 0..g {
                    grad_head += grad_beta_g[gi] * ch.w_g[gi];
                    if let Some(zb) = z_base {
                        let z_idx = zb + gi * n_ch + ch_idx;
                        let z = position[z_idx];
                        let d_log_w = grad_beta_g[gi] * ch.beta_g[gi];
                        grad_eta += d_log_w * z;
                        grad[z_idx] += d_log_w * eta;
                    }
                }
            }
            MediaEffectsDist::Normal => {
                for gi in 0..g {
                    grad_head += grad_beta_g[gi];
                    if let Some(zb) = z_base {
                        let z_idx = zb + gi * n_ch + ch_idx;
                        let z = position[z_idx];
                        grad_eta += grad_beta_g[gi] * z;
                        grad[z_idx] += grad_beta_g[gi] * eta;
                    }
                }
            }
        },
    }

    grad[head_pos] += grad_head * head_dx;
    if let Some(ep) = eta_pos {
        grad[ep] += grad_eta * eta_dx;
    }

    let mut g_alpha = 0.0;
    let mut g_ec = 0.0;
    let mut g_slope = 0.0;
    for gi in 0..g {
        let bg = ch.beta_g[gi];
        let gm_s = grad_m_sum_g[gi];
        for ti in 0..t {
            let idx = gi * t + ti;
            let d_h = grad_mu_gt[idx] * bg + gm_s * revenue_scale_gt[idx];
            g_alpha += d_h * ch.dh_dalpha_gt[idx];
            g_ec += d_h * ch.dh_dec_gt[idx];
            if !slope_fixed {
                g_slope += d_h * ch.dh_dslope_gt[idx];
            }
        }
    }

    grad[alpha_pos] += g_alpha * alpha_dx;
    grad[ec_pos] += g_ec * ec_dx;
    if let Some(sp) = slope_pos {
        grad[sp] += g_slope * slope_dx;
    }
}
