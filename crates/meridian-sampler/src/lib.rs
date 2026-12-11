//! `nuts-rs` と `LogPosteriorBackend` を接続し、マルチスレッド並列 NUTS サンプリングを提供するクレート。

use std::collections::HashMap;

use meridian_backend::{BackendError, ConstrainedParams, CpuF64Backend, LogPosteriorBackend};
use meridian_model::{Distribution, PriorType};
use nuts_rs::{Chain, CpuLogpFunc, CpuMath, DiagNutsSettings, HasDims, LogpError, Settings};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// `nuts-rs` 用の対数確率評価エラー。
#[derive(Debug, Error)]
pub enum SamplerLogpError {
    #[error(transparent)]
    Backend(#[from] BackendError),
}

impl LogpError for SamplerLogpError {
    fn is_recoverable(&self) -> bool {
        matches!(self, Self::Backend(BackendError::NumericalError(_)))
    }
}

/// サンプラー実行時のエラー。
#[derive(Debug, Error)]
pub enum SamplerError {
    #[error("サンプラー設定が不正です: {0}")]
    InvalidConfig(String),

    #[error("チェーン {chain_id} の実行に失敗しました: {message}")]
    ChainFailed { chain_id: usize, message: String },

    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// NUTS サンプリングの設定（既定値は公式 Meridian の設定に合わせる）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SampleConfig {
    /// 並列チェーン数（既定 4）。
    pub n_chains: usize,
    /// ウォームアップ（適応）ステップ数（既定 500）。
    pub n_warmup: usize,
    /// ウォームアップ後に保持するサンプル数（既定 500）。
    pub n_draws: usize,
    /// NUTS 二分木の最大深さ（既定 10、最大 2^10 = 1024 リープフロッグステップ）。
    pub max_tree_depth: u64,
    /// デュアルアベレージングの目標受容確率（既定 0.85）。
    pub target_accept_prob: f64,
    /// 乱数シード（各チェーンは `seed + chain_id` で初期化）。
    pub seed: u64,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 500,
            n_draws: 500,
            max_tree_depth: 10,
            target_accept_prob: 0.85,
            seed: 42,
        }
    }
}

/// 1 チェーン分のサンプリング結果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainTrace {
    pub chain_id: usize,
    /// 非制約空間上の事後サンプル（長さ `n_draws`）。
    pub unconstrained_draws: Vec<Vec<f64>>,
    /// サンプリングフェーズ（ウォームアップ後）の発散回数。
    pub n_divergences: usize,
}

/// 全チェーンの事後サンプルを保持するトレース。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosteriorTrace {
    pub config: SampleConfig,
    pub chains: Vec<ChainTrace>,
}

impl PosteriorTrace {
    /// 全チェーン合計の発散回数。
    pub fn total_divergences(&self) -> usize {
        self.chains.iter().map(|c| c.n_divergences).sum()
    }

    /// 全チェーン × 全ドローの非制約サンプルを `ConstrainedParams` へ並列復元する。
    pub fn constrained_draws(
        &self,
        backend: &CpuF64Backend,
    ) -> Result<Vec<Vec<ConstrainedParams>>, SamplerError> {
        self.chains
            .par_iter()
            .map(|chain| {
                chain
                    .unconstrained_draws
                    .par_iter()
                    .map(|pos| backend.constrain(pos).map_err(SamplerError::from))
                    .collect()
            })
            .collect()
    }
}

/// `LogPosteriorBackend` を `nuts-rs` の `CpuLogpFunc` へ適合させるアダプタ。
pub struct BackendLogpAdapter<'a, B: LogPosteriorBackend> {
    backend: &'a B,
}

impl<'a, B: LogPosteriorBackend> BackendLogpAdapter<'a, B> {
    pub fn new(backend: &'a B) -> Self {
        Self { backend }
    }
}

impl<'a, B: LogPosteriorBackend> HasDims for BackendLogpAdapter<'a, B> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([(
            "unconstrained_parameter".to_string(),
            self.backend.dim() as u64,
        )])
    }
}

impl<'a, B: LogPosteriorBackend> CpuLogpFunc for BackendLogpAdapter<'a, B> {
    type LogpError = SamplerLogpError;
    type ExpandedVector = Vec<f64>;
    type FlowParameters = ();

    fn dim(&self) -> usize {
        self.backend.dim()
    }

    fn logp(&mut self, position: &[f64], grad: &mut [f64]) -> Result<f64, Self::LogpError> {
        self.backend
            .logp_and_grad(position, grad)
            .map_err(SamplerLogpError::from)
    }

    fn expand_vector<R: rand::Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        array: &[f64],
    ) -> Result<Self::ExpandedVector, nuts_rs::CpuMathError> {
        Ok(array.to_vec())
    }
}

/// 任意の `LogPosteriorBackend` に対して、`rayon` による並列 NUTS サンプリングを実行する。
pub fn sample_posterior<B: LogPosteriorBackend>(
    backend: &B,
    config: SampleConfig,
) -> Result<PosteriorTrace, SamplerError> {
    if config.n_chains == 0 {
        return Err(SamplerError::InvalidConfig(
            "n_chains は 1 以上である必要があります".into(),
        ));
    }
    if config.n_draws == 0 {
        return Err(SamplerError::InvalidConfig(
            "n_draws は 1 以上である必要があります".into(),
        ));
    }
    if !(0.0 < config.target_accept_prob && config.target_accept_prob < 1.0) {
        return Err(SamplerError::InvalidConfig(format!(
            "target_accept_prob は (0, 1) の範囲である必要があります: {}",
            config.target_accept_prob
        )));
    }

    let dim = backend.dim();

    let chains: Result<Vec<ChainTrace>, SamplerError> = (0..config.n_chains)
        .into_par_iter()
        .map(|chain_id| {
            let adapter = BackendLogpAdapter::new(backend);
            let math = CpuMath::new(adapter);

            let mut settings = DiagNutsSettings {
                num_tune: config.n_warmup as u64,
                maxdepth: config.max_tree_depth,
                ..Default::default()
            };
            settings.adapt_options.step_size_settings.target_accept = config.target_accept_prob;

            let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(chain_id as u64));
            let mut chain = settings
                .new_chain(chain_id as u64, math, &mut rng)
                .map_err(|e| SamplerError::ChainFailed {
                    chain_id,
                    message: e.to_string(),
                })?;

            // 非制約空間で小さな分散の初期値を生成
            let init_pos: Vec<f64> = (0..dim).map(|_| rng.random_range(-0.25..0.25)).collect();
            chain
                .set_position(&init_pos)
                .map_err(|e| SamplerError::ChainFailed {
                    chain_id,
                    message: format!("初期位置設定失敗: {e}"),
                })?;

            for _ in 0..config.n_warmup {
                chain.draw().map_err(|e| SamplerError::ChainFailed {
                    chain_id,
                    message: format!("ウォームアップ失敗: {e}"),
                })?;
            }

            let mut draws = Vec::with_capacity(config.n_draws);
            let mut n_divergences = 0usize;
            for _ in 0..config.n_draws {
                let (draw, progress) = chain.draw().map_err(|e| SamplerError::ChainFailed {
                    chain_id,
                    message: format!("サンプリング失敗: {e}"),
                })?;
                if progress.diverging {
                    n_divergences += 1;
                }
                draws.push(draw.into_vec());
            }

            Ok(ChainTrace {
                chain_id,
                unconstrained_draws: draws,
                n_divergences,
            })
        })
        .collect();

    Ok(PosteriorTrace {
        config,
        chains: chains?,
    })
}

/// 指定された事前分布から制約空間上の 1 サンプルを引き、対応する非制約空間の値 `u` へ写像して返す。
fn sample_prior_unconstrained(rng: &mut StdRng, dist: Distribution) -> f64 {
    let std_normal = |r: &mut StdRng| -> f64 {
        let u1: f64 = r.random_range(f64::EPSILON..1.0);
        let u2: f64 = r.random_range(0.0..1.0);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    let sample_gamma = |r: &mut StdRng, shape: f64, rate: f64| -> f64 {
        // Marsaglia-Tsang 法（shape < 1 の場合は shape + 1 に変換して調整）
        let (k, scale_adj) = if shape < 1.0 {
            let u: f64 = r.random_range(f64::EPSILON..1.0);
            (shape + 1.0, u.powf(1.0 / shape))
        } else {
            (shape, 1.0)
        };
        let d = k - 1.0 / 3.0;
        let c = (1.0 / (9.0 * d)).sqrt();
        loop {
            let x = std_normal(r);
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u: f64 = r.random_range(f64::EPSILON..1.0);
            if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return (d * v * scale_adj / rate).max(1e-12);
            }
        }
    };
    let logit = |p: f64| -> f64 {
        let p = p.clamp(1e-12, 1.0 - 1e-12);
        (p / (1.0 - p)).ln()
    };

    match dist {
        Distribution::Normal { loc, scale } => loc + scale * std_normal(rng),
        Distribution::HalfNormal { scale } => (scale * std_normal(rng).abs()).max(1e-12).ln(),
        Distribution::LogNormal { loc, scale } => loc + scale * std_normal(rng),
        Distribution::Uniform { .. } => {
            let s: f64 = rng.random_range(1e-6..(1.0 - 1e-6));
            logit(s)
        }
        Distribution::TruncatedNormal {
            loc,
            scale,
            low,
            high,
        } => {
            let x = loop {
                let cand = loc + scale * std_normal(rng);
                if cand > low && cand < high {
                    break cand;
                }
            };
            logit((x - low) / (high - low))
        }
        Distribution::Beta {
            concentration1,
            concentration0,
        } => {
            let g1 = sample_gamma(rng, concentration1, 1.0);
            let g0 = sample_gamma(rng, concentration0, 1.0);
            logit(g1 / (g1 + g0))
        }
        Distribution::Gamma {
            concentration,
            rate,
        } => sample_gamma(rng, concentration, rate).ln(),
        Distribution::Deterministic { .. } => 0.0,
    }
}

/// 事前分布から独立に `n_draws` 個の `ConstrainedParams` サンプルを生成する（`mmm.sample_prior` 相当）。
pub fn sample_prior(
    backend: &CpuF64Backend,
    n_draws: usize,
    seed: u64,
) -> Result<Vec<ConstrainedParams>, SamplerError> {
    let l = backend.layout();
    let spec = backend.spec();
    let prior = &spec.prior;
    let std_normal = Distribution::Normal {
        loc: 0.0,
        scale: 1.0,
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let mut positions = Vec::with_capacity(n_draws);

    for _ in 0..n_draws {
        let mut pos = vec![0.0; l.total_dim];
        for idx in l.tau_g_excl_baseline.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.tau_g_excl_baseline);
        }
        for idx in l.knot_values.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.knot_values);
        }
        for idx in l.gamma_c.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.gamma_c);
        }
        for idx in l.xi_c.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.xi_c);
        }
        for idx in l.z_gc.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, std_normal);
        }
        for idx in l.sigma.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.sigma);
        }
        for (mi, idx) in l.roi_m.clone().enumerate() {
            let d = match spec.media_prior_type {
                PriorType::Roi => prior.roi_m.at(mi),
                PriorType::Coefficient => prior.beta_m.at(mi),
            };
            pos[idx] = sample_prior_unconstrained(&mut rng, d);
        }
        for (mi, idx) in l.eta_m.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.eta_m.at(mi));
        }
        for (mi, idx) in l.alpha_m.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.alpha_m.at(mi));
        }
        for (mi, idx) in l.ec_m.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.ec_m.at(mi));
        }
        for (mi, idx) in l.slope_m.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.slope_m.at(mi));
        }
        for idx in l.z_gm.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, std_normal);
        }
        for (ri, idx) in l.roi_rf.clone().enumerate() {
            let d = match spec.rf_prior_type {
                PriorType::Roi => prior.roi_rf.at(ri),
                PriorType::Coefficient => prior.beta_rf.at(ri),
            };
            pos[idx] = sample_prior_unconstrained(&mut rng, d);
        }
        for (ri, idx) in l.eta_rf.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.eta_rf.at(ri));
        }
        for (ri, idx) in l.alpha_rf.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.alpha_rf.at(ri));
        }
        for (ri, idx) in l.ec_rf.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.ec_rf.at(ri));
        }
        for (ri, idx) in l.slope_rf.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.slope_rf.at(ri));
        }
        for idx in l.z_grf.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, std_normal);
        }
        for (oi, idx) in l.beta_om.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.beta_om.at(oi));
        }
        for (oi, idx) in l.eta_om.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.eta_om.at(oi));
        }
        for (oi, idx) in l.alpha_om.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.alpha_om.at(oi));
        }
        for (oi, idx) in l.ec_om.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.ec_om.at(oi));
        }
        for (oi, idx) in l.slope_om.clone().enumerate() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.slope_om.at(oi));
        }
        for idx in l.z_gom.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, std_normal);
        }
        for idx in l.gamma_n.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.gamma_n);
        }
        for idx in l.xi_n.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, prior.xi_n);
        }
        for idx in l.z_gn.clone() {
            pos[idx] = sample_prior_unconstrained(&mut rng, std_normal);
        }
        positions.push(pos);
    }

    positions
        .par_iter()
        .map(|pos| backend.constrain(pos).map_err(SamplerError::from))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use meridian_data::{SyntheticChannelParams, SyntheticConfig, generate_synthetic_dataset};
    use meridian_model::ModelSpec;

    struct IsotropicNormal {
        mu: f64,
        dim: usize,
    }

    impl LogPosteriorBackend for IsotropicNormal {
        fn dim(&self) -> usize {
            self.dim
        }

        fn logp_and_grad(&self, position: &[f64], grad: &mut [f64]) -> Result<f64, BackendError> {
            let mut logp = 0.0;
            for (&x, g) in position.iter().zip(grad.iter_mut()) {
                let diff = x - self.mu;
                *g = -diff;
                logp += -0.5 * diff * diff;
            }
            Ok(logp)
        }
    }

    #[test]
    fn nuts_smoke_test_isotropic_normal() {
        let backend = IsotropicNormal { mu: 3.0, dim: 2 };
        let trace = sample_posterior(
            &backend,
            SampleConfig {
                n_chains: 2,
                n_warmup: 200,
                n_draws: 300,
                max_tree_depth: 8,
                target_accept_prob: 0.85,
                seed: 42,
            },
        )
        .expect("sample_posterior");

        assert_eq!(trace.chains.len(), 2);
        assert_eq!(trace.total_divergences(), 0);
        let all_x0: Vec<f64> = trace
            .chains
            .iter()
            .flat_map(|c| c.unconstrained_draws.iter().map(|d| d[0]))
            .collect();
        let mean = all_x0.iter().sum::<f64>() / (all_x0.len() as f64);
        assert!(
            (mean - 3.0).abs() < 0.2,
            "expected mean near 3.0, got {mean}"
        );
    }

    fn quantile(sorted: &[f64], q: f64) -> f64 {
        let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
        sorted[idx]
    }

    #[test]
    fn synthetic_mmm_parameter_recovery_4_chains() {
        // 4 地域 × 40 週・2 チャネルの合成データで真の ROI・減衰率を 4 チェーン NUTS で復元検証
        let cfg = SyntheticConfig {
            n_geos: 4,
            n_times: 40,
            channels: vec![
                SyntheticChannelParams {
                    name: "tv".into(),
                    alpha: 0.35,
                    ec: 1.0,
                    slope: 1.0,
                    beta: 0.8,
                    unit_cost: 0.5,
                },
                SyntheticChannelParams {
                    name: "search".into(),
                    alpha: 0.65,
                    ec: 1.0,
                    slope: 1.0,
                    beta: 0.6,
                    unit_cost: 0.4,
                },
            ],
            n_controls: 1,
            max_lag: 4,
            noise_sigma: 0.04,
            seed: 123,
            ..Default::default()
        };
        let ds = generate_synthetic_dataset(cfg).expect("synthetic");

        let spec = ModelSpec {
            max_lag: 4,
            n_knots: Some(6),
            ..Default::default()
        };
        let backend = CpuF64Backend::new(&ds.input, spec, None).expect("backend");

        let trace = sample_posterior(
            &backend,
            SampleConfig {
                n_chains: 4,
                n_warmup: 300,
                n_draws: 300,
                max_tree_depth: 10,
                target_accept_prob: 0.85,
                seed: 7,
            },
        )
        .expect("sample_posterior");

        let constrained = trace.constrained_draws(&backend).expect("constrain");
        assert_eq!(constrained.len(), 4);

        // 各チャネルの ROI と alpha が事後 95% 信用区間内に収まることを確認
        for mi in 0..2 {
            let mut rois: Vec<f64> = constrained
                .iter()
                .flat_map(|ch| ch.iter().map(|p| p.roi_m[mi]))
                .collect();
            rois.sort_by(|a, b| a.total_cmp(b));
            let roi_lo = quantile(&rois, 0.025);
            let roi_hi = quantile(&rois, 0.975);
            let true_roi = ds.true_roi_m[mi];
            assert!(
                roi_lo <= true_roi && true_roi <= roi_hi,
                "channel {mi} true ROI {true_roi:.4} outside 95% CI [{roi_lo:.4}, {roi_hi:.4}]"
            );

            let mut alphas: Vec<f64> = constrained
                .iter()
                .flat_map(|ch| ch.iter().map(|p| p.alpha_m[mi]))
                .collect();
            alphas.sort_by(|a, b| a.total_cmp(b));
            let alpha_lo = quantile(&alphas, 0.025);
            let alpha_hi = quantile(&alphas, 0.975);
            let true_alpha = ds.config.channels[mi].alpha;
            assert!(
                alpha_lo <= true_alpha && true_alpha <= alpha_hi,
                "channel {mi} true alpha {true_alpha:.4} outside 95% CI [{alpha_lo:.4}, {alpha_hi:.4}]"
            );
        }
    }

    #[test]
    fn extended_model_rf_organic_non_media_samples_cleanly() {
        use meridian_data::Array3D;

        let cfg = SyntheticConfig {
            n_geos: 3,
            n_times: 24,
            n_controls: 1,
            max_lag: 3,
            ..Default::default()
        };
        let mut ds = generate_synthetic_dataset(cfg).unwrap();
        let g = ds.input.n_geos();
        let t = ds.input.n_times();

        let mut reach = Array3D::zeros(g, t, 1);
        let mut freq = Array3D::zeros(g, t, 1);
        let mut rf_spend = Array3D::zeros(g, t, 1);
        let mut organic = Array3D::zeros(g, t, 1);
        let mut non_media = Array3D::zeros(g, t, 1);
        for gi in 0..g {
            let pop = ds.input.population[gi];
            for ti in 0..t {
                let r_val = (0.4 + 0.1 * ((gi + ti) % 5) as f64) * pop;
                reach.set(gi, ti, 0, r_val);
                freq.set(gi, ti, 0, 1.5 + 0.3 * ((gi + ti) % 4) as f64);
                rf_spend.set(gi, ti, 0, r_val * 0.25);
                organic.set(gi, ti, 0, (0.3 + 0.08 * (ti % 5) as f64) * pop);
                non_media.set(gi, ti, 0, ((ti as f64) * 0.4).sin());
            }
        }
        ds.input.rf_channels = vec!["video_rf".into()];
        ds.input.reach = Some(reach);
        ds.input.frequency = Some(freq);
        ds.input.rf_spend = Some(rf_spend);
        ds.input.organic_media_channels = vec!["organic_social".into()];
        ds.input.organic_media = Some(organic);
        ds.input.non_media_treatments = vec!["discount".into()];
        ds.input.non_media_data = Some(non_media);

        let spec = ModelSpec {
            max_lag: 3,
            unique_sigma_for_each_geo: true,
            n_knots: Some(4),
            ..Default::default()
        };
        let backend = CpuF64Backend::new(&ds.input, spec, None).unwrap();
        let trace = sample_posterior(
            &backend,
            SampleConfig {
                n_chains: 2,
                n_warmup: 150,
                n_draws: 150,
                max_tree_depth: 8,
                target_accept_prob: 0.85,
                seed: 21,
            },
        )
        .expect("extended model sampling");
        let draws = trace.constrained_draws(&backend).expect("constrain");
        assert_eq!(draws.len(), 2);
        assert_eq!(draws[0].len(), 150);
        assert!(draws[0][0].roi_rf[0].is_finite() && draws[0][0].roi_rf[0] > 0.0);
        assert!(draws[0][0].beta_om[0].is_finite() && draws[0][0].beta_om[0] > 0.0);
    }

    #[test]
    fn sample_prior_draws_valid_distribution() {
        let ds = generate_synthetic_dataset(SyntheticConfig::default()).unwrap();
        let spec = ModelSpec::default();
        let backend = CpuF64Backend::new(&ds.input, spec, None).unwrap();
        let prior_draws = sample_prior(&backend, 200, 99).expect("sample_prior");
        assert_eq!(prior_draws.len(), 200);
        assert!(
            prior_draws
                .iter()
                .all(|p| p.roi_m.iter().all(|&r| r > 0.0 && r.is_finite()))
        );
        assert!(
            prior_draws
                .iter()
                .all(|p| p.alpha_m.iter().all(|&a| a > 0.0 && a < 1.0))
        );
    }
}
