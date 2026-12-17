//! CPU `f64` 解析勾配による Meridian 対数事後確率バックエンド（基準リファレンス実装）。

use std::cell::RefCell;
use std::ops::Range;

use meridian_data::{Array3D, InputData, ScaledInputData};
use meridian_model::{
    Distribution, KnotBasis, MediaEffectsDist, ModelSpec, PriorParam, PriorType,
    adstock_weights_and_grad_into, transform_media_1d, transform_media_1d_into, transform_rf_1d,
    transform_rf_1d_into,
};
use serde::{Deserialize, Serialize};

use crate::bijector::{accumulate_prior, unconstrained_to_constrained};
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
    /// メディア期間数 `T_m`（`>= T`）。
    n_media_times: usize,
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

        let knot_basis = KnotBasis::for_spec(&spec, g, t);
        let baseline_geo = spec.baseline_geo.unwrap_or(0);
        if baseline_geo >= g {
            return Err(BackendError::NumericalError(format!(
                "baseline_geo ({baseline_geo}) が地域数 ({g}) の範囲外です"
            )));
        }
        if let Some(mask) = &spec.holdout_mask
            && mask.len() != g * t
        {
            return Err(BackendError::DimensionMismatch {
                expected: g * t,
                actual: mask.len(),
            });
        }
        let holdout_mask = spec.holdout_mask.clone();
        let layout = ParamLayout::build(g, t, knot_basis.n_knots(), c, m, r, o, n, &spec);

        let media_series = (0..m).map(|mi| scaled.media_scaled.series(mi)).collect();
        let (reach_series, freq_series) = match (&scaled.reach_scaled, &input.frequency) {
            (Some(reach), Some(freq)) => (
                (0..r).map(|ri| reach.series(ri)).collect(),
                (0..r).map(|ri| freq.series(ri)).collect(),
            ),
            _ => (
                vec![vec![vec![0.0; tm]; g]; r],
                vec![vec![vec![0.0; tm]; g]; r],
            ),
        };
        let organic_series = match &scaled.organic_media_scaled {
            Some(om) => (0..o).map(|oi| om.series(oi)).collect(),
            None => vec![vec![vec![0.0; tm]; g]; o],
        };

        let revenue_scale_gt = input.revenue_scale_gt(scaled.kpi_transformer.std);

        let mut total_cost_m = vec![0.0; m];
        for mi in 0..m {
            let sum = input.media_spend.sum_k(mi, 0..t);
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
                let sum = rf_spend.sum_k(ri, 0..t);
                if sum <= 0.0 {
                    return Err(BackendError::NumericalError(format!(
                        "R&F チャネル {ri} の総広告費が 0 以下です"
                    )));
                }
                total_cost_rf[ri] = sum;
            }
        }

        let controls_scaled = scaled
            .controls_scaled
            .map(Array3D::into_vec)
            .unwrap_or_default();
        let non_media_scaled = scaled
            .non_media_scaled
            .map(Array3D::into_vec)
            .unwrap_or_default();

        Ok(Self {
            spec,
            knot_basis,
            layout,
            baseline_geo,
            holdout_mask,
            kpi_scaled: scaled.kpi_scaled.into_vec(),
            controls_scaled,
            media_series,
            reach_series,
            freq_series,
            organic_series,
            non_media_scaled,
            revenue_scale_gt,
            total_cost_m,
            total_cost_rf,
            n_media_times: tm,
        })
    }

    pub fn layout(&self) -> &ParamLayout {
        &self.layout
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    // 以下は GPU バックエンド等が同じ前処理結果を再計算せずに共有するためのアクセサ。

    pub fn knot_basis(&self) -> &KnotBasis {
        &self.knot_basis
    }

    /// スケーリング済み KPI（行優先 `[G * T]`）。
    pub fn kpi_scaled(&self) -> &[f64] {
        &self.kpi_scaled
    }

    /// スケーリング済み統制変数（行優先 `[G * T * C]`）。
    pub fn controls_scaled(&self) -> &[f64] {
        &self.controls_scaled
    }

    /// 行優先 `[G * T]` の収益スケール。
    pub fn revenue_scale_gt(&self) -> &[f64] {
        &self.revenue_scale_gt
    }

    /// 通常メディアのチャネル別総広告費。
    pub fn total_cost_m(&self) -> &[f64] {
        &self.total_cost_m
    }

    /// スケーリング済み通常メディア系列 `[M][G][T_m]`。
    pub fn media_series(&self) -> &[Vec<Vec<f64>>] {
        &self.media_series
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
        let o = l.n_organic;
        let n = l.n_non_media;
        let prior = &self.spec.prior;
        let values = |r: &Range<usize>, dist: Distribution| -> Vec<f64> {
            position[r.clone()]
                .iter()
                .map(|&u| unconstrained_to_constrained(u, dist))
                .collect()
        };

        let mut tau_g = vec![0.0; g];
        let mut excl_idx = 0usize;
        for gi in 0..g {
            if gi != self.baseline_geo {
                let u = position[l.tau_g_excl_baseline.start + excl_idx];
                tau_g[gi] = unconstrained_to_constrained(u, prior.tau_g_excl_baseline);
                excl_idx += 1;
            }
        }
        let knot_values = values(&l.knot_values, prior.knot_values);
        let gamma_c = values(&l.gamma_c, prior.gamma_c);
        let xi_c = if g > 1 {
            values(&l.xi_c, prior.xi_c)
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
        let sigma = values(&l.sigma, prior.sigma);

        // チャネル系パラメータは logp と同じ評価器で値だけ取り出す（対数密度・勾配は捨てる）。
        let mut unused_logp = 0.0;
        let mut unused_grad = vec![0.0; l.total_dim];
        let mut channel_priors = |kind: &ChannelKind| {
            let mut pr = ChannelPriors::default();
            eval_channel_priors(
                kind,
                g,
                position,
                &mut unused_logp,
                &mut unused_grad,
                &mut pr,
            );
            pr
        };
        let media_kind = self.media_kind();
        let rf_kind = self.rf_kind();
        let organic_kind = self.organic_kind();
        let pm = channel_priors(&media_kind);
        let prf = channel_priors(&rf_kind);
        let pom = channel_priors(&organic_kind);

        let (roi_m, beta_m, beta_gm) = self.constrain_paid_channels(
            &media_kind,
            &pm,
            position,
            &self.total_cost_m,
            self.spec.media_prior_type,
            |mi, gi| {
                transform_media_1d(
                    &self.media_series[mi][gi],
                    t,
                    pm.alpha[mi],
                    pm.ec[mi],
                    pm.slope[mi],
                    self.spec.max_lag,
                    self.spec.adstock_decay_type,
                    self.spec.hill_before_adstock,
                )
                .values
            },
        )?;
        let (roi_rf, beta_rf, beta_grf) = self.constrain_paid_channels(
            &rf_kind,
            &prf,
            position,
            &self.total_cost_rf,
            self.spec.rf_prior_type,
            |ri, gi| {
                transform_rf_1d(
                    &self.reach_series[ri][gi],
                    &self.freq_series[ri][gi],
                    t,
                    prf.alpha[ri],
                    prf.ec[ri],
                    prf.slope[ri],
                    self.spec.max_lag,
                    self.spec.adstock_decay_type,
                )
                .values
            },
        )?;

        // オーガニック媒体
        let mut beta_gom = vec![0.0; g * o];
        for oi in 0..o {
            for gi in 0..g {
                let z = geo_z(position, &l.z_gom, o, gi, oi);
                beta_gom[gi * o + oi] = match self.spec.media_effects_dist {
                    MediaEffectsDist::LogNormal => pom.head[oi] * (pom.eta[oi] * z).exp(),
                    MediaEffectsDist::Normal => pom.head[oi] + pom.eta[oi] * z,
                };
            }
        }

        let gamma_n = values(&l.gamma_n, prior.gamma_n);
        let xi_n = if g > 1 {
            values(&l.xi_n, prior.xi_n)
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
            eta_m: pm.eta,
            alpha_m: pm.alpha,
            ec_m: pm.ec,
            slope_m: pm.slope,
            beta_m,
            beta_gm,
            roi_rf,
            eta_rf: prf.eta,
            alpha_rf: prf.alpha,
            ec_rf: prf.ec,
            slope_rf: prf.slope,
            beta_rf,
            beta_grf,
            beta_om: pom.head,
            eta_om: pom.eta,
            alpha_om: pom.alpha,
            ec_om: pom.ec,
            slope_om: pom.slope,
            beta_gom,
            gamma_n,
            xi_n,
            gamma_gn,
        })
    }

    /// 有料チャネル 1 種別ぶんの `(roi, beta, beta_g[G * n])` を復元する。
    ///
    /// `transform(ch, gi)` はチャネル `ch`・地域 `gi` の変換後系列（長さ `T`）を返す。
    fn constrain_paid_channels(
        &self,
        kind: &ChannelKind,
        pr: &ChannelPriors,
        position: &[f64],
        total_cost: &[f64],
        prior_type: PriorType,
        transform: impl Fn(usize, usize) -> Vec<f64>,
    ) -> Result<PaidChannelValues, BackendError> {
        let g = self.layout.n_geos;
        let t = self.layout.n_times;
        let n_ch = kind.head.len();
        let mut roi = vec![0.0; n_ch];
        let mut beta = vec![0.0; n_ch];
        let mut beta_g_all = vec![0.0; g * n_ch];
        let mut w_g = vec![1.0; g];
        let mut beta_g = vec![0.0; g];
        for i in 0..n_ch {
            let m_sum_g: Vec<f64> = (0..g)
                .map(|gi| {
                    let values = transform(i, gi);
                    (0..t)
                        .map(|ti| self.revenue_scale_gt[gi * t + ti] * values[ti])
                        .sum()
                })
                .collect();
            let z_g: Vec<f64> = (0..g)
                .map(|gi| geo_z(position, kind.z, n_ch, gi, i))
                .collect();
            let (_, bm) = solve_channel_betas(
                pr.head[i],
                total_cost[i],
                pr.eta[i],
                &z_g,
                &m_sum_g,
                self.spec.media_effects_dist,
                prior_type,
                &mut w_g,
                &mut beta_g,
            )?;
            beta[i] = bm;
            roi[i] = match prior_type {
                PriorType::Roi => pr.head[i],
                PriorType::Coefficient => {
                    let mut total_inc = 0.0;
                    for gi in 0..g {
                        total_inc += beta_g[gi] * m_sum_g[gi];
                    }
                    total_inc / total_cost[i]
                }
            };
            for gi in 0..g {
                beta_g_all[gi * n_ch + i] = beta_g[gi];
            }
        }
        Ok((roi, beta, beta_g_all))
    }

    fn media_kind(&self) -> ChannelKind<'_> {
        let (l, p) = (&self.layout, &self.spec.prior);
        ChannelKind {
            head: &l.roi_m,
            eta: &l.eta_m,
            alpha: &l.alpha_m,
            ec: &l.ec_m,
            slope: &l.slope_m,
            z: &l.z_gm,
            head_prior: match self.spec.media_prior_type {
                PriorType::Roi => &p.roi_m,
                PriorType::Coefficient => &p.beta_m,
            },
            eta_prior: &p.eta_m,
            alpha_prior: &p.alpha_m,
            ec_prior: &p.ec_m,
            slope_prior: &p.slope_m,
        }
    }

    fn rf_kind(&self) -> ChannelKind<'_> {
        let (l, p) = (&self.layout, &self.spec.prior);
        ChannelKind {
            head: &l.roi_rf,
            eta: &l.eta_rf,
            alpha: &l.alpha_rf,
            ec: &l.ec_rf,
            slope: &l.slope_rf,
            z: &l.z_grf,
            head_prior: match self.spec.rf_prior_type {
                PriorType::Roi => &p.roi_rf,
                PriorType::Coefficient => &p.beta_rf,
            },
            eta_prior: &p.eta_rf,
            alpha_prior: &p.alpha_rf,
            ec_prior: &p.ec_rf,
            slope_prior: &p.slope_rf,
        }
    }

    fn organic_kind(&self) -> ChannelKind<'_> {
        let (l, p) = (&self.layout, &self.spec.prior);
        ChannelKind {
            head: &l.beta_om,
            eta: &l.eta_om,
            alpha: &l.alpha_om,
            ec: &l.ec_om,
            slope: &l.slope_om,
            z: &l.z_gom,
            head_prior: &p.beta_om,
            eta_prior: &p.eta_om,
            alpha_prior: &p.alpha_om,
            ec_prior: &p.ec_om,
            slope_prior: &p.slope_om,
        }
    }
}

/// 有料チャネル 1 種別ぶんの `(roi, beta, beta_g[G * n])`。
type PaidChannelValues = (Vec<f64>, Vec<f64>, Vec<f64>);

/// 地域別標準正規 `z[gi, ch]`。地域が 1 つなら枠がないため 0。
#[inline]
fn geo_z(position: &[f64], z: &Range<usize>, n_ch: usize, gi: usize, ch: usize) -> f64 {
    if z.is_empty() {
        0.0
    } else {
        position[z.start + gi * n_ch + ch]
    }
}

/// メディア系チャネル 1 種別（通常メディア・R&F・オーガニック）のパラメータ配置と事前分布。
///
/// `head` は ROI 方式なら ROI、係数方式・オーガニックなら係数 `beta`。
struct ChannelKind<'a> {
    head: &'a Range<usize>,
    eta: &'a Range<usize>,
    alpha: &'a Range<usize>,
    ec: &'a Range<usize>,
    slope: &'a Range<usize>,
    z: &'a Range<usize>,
    head_prior: &'a PriorParam,
    eta_prior: &'a PriorParam,
    alpha_prior: &'a PriorParam,
    ec_prior: &'a PriorParam,
    slope_prior: &'a PriorParam,
}

/// `ChannelKind` 1 種別ぶんの制約空間の値と `dx/du`。
#[derive(Default)]
struct ChannelPriors {
    head: Vec<f64>,
    head_dx: Vec<f64>,
    eta: Vec<f64>,
    eta_dx: Vec<f64>,
    alpha: Vec<f64>,
    alpha_dx: Vec<f64>,
    ec: Vec<f64>,
    ec_dx: Vec<f64>,
    slope: Vec<f64>,
    slope_dx: Vec<f64>,
}

/// チャネル種別の事前分布（head・eta・alpha・ec・slope の順、続いて `z`）を評価して加算する。
fn eval_channel_priors(
    kind: &ChannelKind,
    g: usize,
    position: &[f64],
    logp: &mut f64,
    grad: &mut [f64],
    out: &mut ChannelPriors,
) {
    let n_ch = kind.head.len();
    for v in [
        &mut out.head,
        &mut out.head_dx,
        &mut out.eta,
        &mut out.eta_dx,
        &mut out.alpha,
        &mut out.alpha_dx,
        &mut out.ec,
        &mut out.ec_dx,
        &mut out.slope,
        &mut out.slope_dx,
    ] {
        v.resize(n_ch, 0.0);
    }
    for i in 0..n_ch {
        let ev = accumulate_prior(
            position,
            kind.head.start + i,
            kind.head_prior.at(i),
            logp,
            grad,
        );
        (out.head[i], out.head_dx[i]) = (ev.value, ev.dx_du);
        (out.eta[i], out.eta_dx[i]) = if g > 1 {
            let ev = accumulate_prior(
                position,
                kind.eta.start + i,
                kind.eta_prior.at(i),
                logp,
                grad,
            );
            (ev.value, ev.dx_du)
        } else {
            (0.0, 0.0)
        };
        let ev = accumulate_prior(
            position,
            kind.alpha.start + i,
            kind.alpha_prior.at(i),
            logp,
            grad,
        );
        (out.alpha[i], out.alpha_dx[i]) = (ev.value, ev.dx_du);
        let ev = accumulate_prior(position, kind.ec.start + i, kind.ec_prior.at(i), logp, grad);
        (out.ec[i], out.ec_dx[i]) = (ev.value, ev.dx_du);
        let ev = accumulate_prior(
            position,
            kind.slope.start + i,
            kind.slope_prior.at(i),
            logp,
            grad,
        );
        (out.slope[i], out.slope_dx[i]) = (ev.value, ev.dx_du);
    }
    for idx in kind.z.clone() {
        accumulate_prior(position, idx, STD_NORMAL, logp, grad);
    }
}

const STD_NORMAL: Distribution = Distribution::Normal {
    loc: 0.0,
    scale: 1.0,
};

/// 地域別係数 `beta_g`（LogNormal では重み `w_g` も）を求め、`(ROI 分母, beta_m)` を返す。
///
/// ROI 方式は `head` を ROI として係数を逆算し、係数方式は `head` をそのまま `beta_m` とする（分母 1）。
#[allow(clippy::too_many_arguments)]
fn solve_channel_betas(
    head: f64,
    total_cost: f64,
    eta: f64,
    z_g: &[f64],
    m_sum_g: &[f64],
    dist: MediaEffectsDist,
    prior_type: PriorType,
    w_g: &mut [f64],
    beta_g: &mut [f64],
) -> Result<(f64, f64), BackendError> {
    let g = m_sum_g.len();
    let check = |d: f64| {
        if d <= 0.0 || !d.is_finite() {
            Err(BackendError::NumericalError(
                "ROI 再パラメータ化の分母が非正または非有限です".into(),
            ))
        } else {
            Ok(d)
        }
    };
    match (prior_type, dist) {
        (PriorType::Roi, MediaEffectsDist::LogNormal) => {
            let mut d = 0.0;
            for gi in 0..g {
                let w = (eta * z_g[gi]).exp();
                w_g[gi] = w;
                d += w * m_sum_g[gi];
            }
            let d = check(d)?;
            let ratio = head * total_cost / d;
            for gi in 0..g {
                beta_g[gi] = ratio * w_g[gi];
            }
            Ok((d, ratio.ln()))
        }
        (PriorType::Roi, MediaEffectsDist::Normal) => {
            let mut d = 0.0;
            let mut z_m_sum = 0.0;
            for gi in 0..g {
                d += m_sum_g[gi];
                z_m_sum += z_g[gi] * m_sum_g[gi];
            }
            let d = check(d)?;
            let bm = (head * total_cost - eta * z_m_sum) / d;
            for gi in 0..g {
                beta_g[gi] = bm + eta * z_g[gi];
            }
            Ok((d, bm))
        }
        (PriorType::Coefficient, MediaEffectsDist::LogNormal) => {
            for gi in 0..g {
                let w = (eta * z_g[gi]).exp();
                w_g[gi] = w;
                beta_g[gi] = head * w;
            }
            Ok((1.0, head))
        }
        (PriorType::Coefficient, MediaEffectsDist::Normal) => {
            for gi in 0..g {
                beta_g[gi] = head + eta * z_g[gi];
            }
            Ok((1.0, head))
        }
    }
}

/// チャネル 1 本ぶんの変換結果と係数のキャッシュ（オーガニックは `m_sum_g`・`denom` を使わない）。
#[derive(Default)]
struct ChannelCache {
    h_gt: Vec<f64>,
    dh_dalpha_gt: Vec<f64>,
    dh_dec_gt: Vec<f64>,
    dh_dslope_gt: Vec<f64>,
    m_sum_g: Vec<f64>,
    w_g: Vec<f64>,
    denom: f64,
    beta_g: Vec<f64>,
}

impl ChannelCache {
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

    media: ChannelPriors,
    rf: ChannelPriors,
    organic: ChannelPriors,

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

    media_caches: Vec<ChannelCache>,
    rf_caches: Vec<ChannelCache>,
    organic_caches: Vec<ChannelCache>,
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
            let ev = accumulate_prior(position, p_idx, prior.tau_g_excl_baseline, &mut logp, grad);
            (s.tau_g[gi], s.tau_dx[gi]) = (ev.value, ev.dx_du);
            s.tau_pos_map[gi] = Some(p_idx);
            excl_idx += 1;
        }

        s.knot_vals.resize(l.n_knots, 0.0);
        s.knot_dx.resize(l.n_knots, 0.0);
        for k in 0..l.n_knots {
            let ev = accumulate_prior(
                position,
                l.knot_values.start + k,
                prior.knot_values,
                &mut logp,
                grad,
            );
            (s.knot_vals[k], s.knot_dx[k]) = (ev.value, ev.dx_du);
        }

        s.gamma_c.resize(c, 0.0);
        s.gamma_dx.resize(c, 0.0);
        s.xi_c.resize(c, 0.0);
        s.xi_c_dx.resize(c, 0.0);
        for ci in 0..c {
            let ev = accumulate_prior(
                position,
                l.gamma_c.start + ci,
                prior.gamma_c,
                &mut logp,
                grad,
            );
            (s.gamma_c[ci], s.gamma_dx[ci]) = (ev.value, ev.dx_du);
            (s.xi_c[ci], s.xi_c_dx[ci]) = if g > 1 {
                let ev = accumulate_prior(position, l.xi_c.start + ci, prior.xi_c, &mut logp, grad);
                (ev.value, ev.dx_du)
            } else {
                (0.0, 0.0)
            };
        }
        s.gamma_gc.resize(g * c, 0.0);
        for gi in 0..g {
            for ci in 0..c {
                s.gamma_gc[gi * c + ci] = if g > 1 {
                    let z_idx = l.z_gc.start + gi * c + ci;
                    accumulate_prior(position, z_idx, STD_NORMAL, &mut logp, grad);
                    s.gamma_c[ci] + s.xi_c[ci] * position[z_idx]
                } else {
                    s.gamma_c[ci]
                };
            }
        }

        s.gamma_n.resize(n, 0.0);
        s.gamma_n_dx.resize(n, 0.0);
        s.xi_n.resize(n, 0.0);
        s.xi_n_dx.resize(n, 0.0);
        for ni in 0..n {
            let ev = accumulate_prior(
                position,
                l.gamma_n.start + ni,
                prior.gamma_n,
                &mut logp,
                grad,
            );
            (s.gamma_n[ni], s.gamma_n_dx[ni]) = (ev.value, ev.dx_du);
            (s.xi_n[ni], s.xi_n_dx[ni]) = if g > 1 {
                let ev = accumulate_prior(position, l.xi_n.start + ni, prior.xi_n, &mut logp, grad);
                (ev.value, ev.dx_du)
            } else {
                (0.0, 0.0)
            };
        }
        s.gamma_gn.resize(g * n, 0.0);
        for gi in 0..g {
            for ni in 0..n {
                s.gamma_gn[gi * n + ni] = if g > 1 {
                    let z_idx = l.z_gn.start + gi * n + ni;
                    accumulate_prior(position, z_idx, STD_NORMAL, &mut logp, grad);
                    s.gamma_n[ni] + s.xi_n[ni] * position[z_idx]
                } else {
                    s.gamma_n[ni]
                };
            }
        }

        s.sigma_vals.resize(sigma_len, 0.0);
        s.sigma_dx.resize(sigma_len, 0.0);
        for si in 0..sigma_len {
            let ev = accumulate_prior(position, l.sigma.start + si, prior.sigma, &mut logp, grad);
            (s.sigma_vals[si], s.sigma_dx[si]) = (ev.value, ev.dx_du);
        }

        // メディア系チャネルの事前分布
        let media_kind = self.media_kind();
        let rf_kind = self.rf_kind();
        let organic_kind = self.organic_kind();
        eval_channel_priors(&media_kind, g, position, &mut logp, grad, &mut s.media);
        eval_channel_priors(&rf_kind, g, position, &mut logp, grad, &mut s.rf);
        eval_channel_priors(&organic_kind, g, position, &mut logp, grad, &mut s.organic);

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
                let base = idx * c;
                for ci in 0..c {
                    val += s.gamma_gc[gc_base + ci] * self.controls_scaled[base + ci];
                }
                let base = idx * n;
                for ni in 0..n {
                    val += s.gamma_gn[gn_base + ni] * self.non_media_scaled[base + ni];
                }
                s.mu_gt[idx] = val;
            }
        }

        // 1D 変換用スクラッチ領域を最大時系列長に合わせる
        let max_tm = self.n_media_times;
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
        let need_slope_grad_m = !media_kind.slope.is_empty();
        s.media_caches.resize_with(m, ChannelCache::default);
        for mi in 0..m {
            adstock_weights_and_grad_into(
                s.media.alpha[mi],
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
                    s.media.ec[mi],
                    s.media.slope[mi],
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
                s.z_g_buf[gi] = geo_z(position, &l.z_gm, m, gi, mi);
            }
            (cache.denom, _) = solve_channel_betas(
                s.media.head[mi],
                self.total_cost_m[mi],
                s.media.eta[mi],
                &s.z_g_buf,
                &cache.m_sum_g,
                self.spec.media_effects_dist,
                self.spec.media_prior_type,
                &mut cache.w_g,
                &mut cache.beta_g,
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
        let need_slope_grad_rf = !rf_kind.slope.is_empty();
        s.rf_caches.resize_with(r, ChannelCache::default);
        for ri in 0..r {
            adstock_weights_and_grad_into(
                s.rf.alpha[ri],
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
                    s.rf.ec[ri],
                    s.rf.slope[ri],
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
                s.z_g_buf[gi] = geo_z(position, &l.z_grf, r, gi, ri);
            }
            (cache.denom, _) = solve_channel_betas(
                s.rf.head[ri],
                self.total_cost_rf[ri],
                s.rf.eta[ri],
                &s.z_g_buf,
                &cache.m_sum_g,
                self.spec.media_effects_dist,
                self.spec.rf_prior_type,
                &mut cache.w_g,
                &mut cache.beta_g,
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
        let need_slope_grad_om = !organic_kind.slope.is_empty();
        s.organic_caches.resize_with(o, ChannelCache::default);
        for oi in 0..o {
            adstock_weights_and_grad_into(
                s.organic.alpha[oi],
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
                    s.organic.ec[oi],
                    s.organic.slope[oi],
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
                let z = geo_z(position, &l.z_gom, o, gi, oi);
                let (w, bg) = match self.spec.media_effects_dist {
                    MediaEffectsDist::LogNormal => {
                        let w = (s.organic.eta[oi] * z).exp();
                        (w, s.organic.head[oi] * w)
                    }
                    MediaEffectsDist::Normal => (1.0, s.organic.head[oi] + s.organic.eta[oi] * z),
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
                let base = idx * c;
                for ci in 0..c {
                    s.sum_gc[ci] += g_gt * self.controls_scaled[base + ci];
                }
                let base = idx * n;
                for ni in 0..n {
                    s.sum_gn[ni] += g_gt * self.non_media_scaled[base + ni];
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

        // 有料チャネル（通常メディア・R&F）逆伝播
        for (kind, pr, caches, total_cost, prior_type) in [
            (
                &media_kind,
                &s.media,
                &s.media_caches,
                &self.total_cost_m,
                self.spec.media_prior_type,
            ),
            (
                &rf_kind,
                &s.rf,
                &s.rf_caches,
                &self.total_cost_rf,
                self.spec.rf_prior_type,
            ),
        ] {
            for (i, ch) in caches.iter().enumerate() {
                backprop_paid_channel(
                    ch,
                    kind,
                    pr,
                    i,
                    t,
                    total_cost[i],
                    self.spec.media_effects_dist,
                    prior_type,
                    &self.revenue_scale_gt,
                    &s.grad_mu_gt,
                    position,
                    grad,
                    &mut s.grad_beta_g,
                    &mut s.grad_m_sum_g,
                );
            }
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
                    if need_slope_grad_om {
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
                            grad[z_idx] += d_log_w * s.organic.eta[oi];
                        }
                    }
                    MediaEffectsDist::Normal => {
                        g_beta += grad_bg;
                        if g > 1 {
                            let z_idx = l.z_gom.start + gi * o + oi;
                            let z = position[z_idx];
                            g_eta += grad_bg * z;
                            grad[z_idx] += grad_bg * s.organic.eta[oi];
                        }
                    }
                }
            }

            grad[l.beta_om.start + oi] += g_beta * s.organic.head_dx[oi];
            if g > 1 {
                grad[l.eta_om.start + oi] += g_eta * s.organic.eta_dx[oi];
            }
            grad[l.alpha_om.start + oi] += g_alpha * s.organic.alpha_dx[oi];
            grad[l.ec_om.start + oi] += g_ec * s.organic.ec_dx[oi];
            if need_slope_grad_om {
                grad[l.slope_om.start + oi] += g_slope * s.organic.slope_dx[oi];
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
fn backprop_paid_channel(
    ch: &ChannelCache,
    kind: &ChannelKind,
    pr: &ChannelPriors,
    ch_idx: usize,
    t: usize,
    total_cost: f64,
    dist: MediaEffectsDist,
    prior_type: PriorType,
    revenue_scale_gt: &[f64],
    grad_mu_gt: &[f64],
    position: &[f64],
    grad: &mut [f64],
    grad_beta_g: &mut [f64],
    grad_m_sum_g: &mut [f64],
) {
    let g = ch.m_sum_g.len();
    let n_ch = kind.head.len();
    let head_param = pr.head[ch_idx];
    let eta = pr.eta[ch_idx];
    let slope_fixed = kind.slope.is_empty();
    let z_base = (!kind.z.is_empty()).then_some(kind.z.start);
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

    grad[kind.head.start + ch_idx] += grad_head * pr.head_dx[ch_idx];
    if !kind.eta.is_empty() {
        grad[kind.eta.start + ch_idx] += grad_eta * pr.eta_dx[ch_idx];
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

    grad[kind.alpha.start + ch_idx] += g_alpha * pr.alpha_dx[ch_idx];
    grad[kind.ec.start + ch_idx] += g_ec * pr.ec_dx[ch_idx];
    if !slope_fixed {
        grad[kind.slope.start + ch_idx] += g_slope * pr.slope_dx[ch_idx];
    }
}
