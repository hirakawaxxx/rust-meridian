//! 対数事後確率密度およびその勾配を計算するバックエンド抽象化層。
//!
//! まず CPU `f64` の解析勾配実装（`CpuF64Backend`）を基準リファレンスとして構築し、
//! 後段のフェーズで Metal / Vulkan 向け GPU バックエンドを同一トレイトで差し替え可能にする。

pub mod bijector;
pub mod cpu_f64;

pub use cpu_f64::{ConstrainedParams, CpuF64Backend, ParamLayout};

use thiserror::Error;

/// バックエンド評価時のエラー。
#[derive(Debug, Error)]
pub enum BackendError {
    #[error("パラメータ次元が一致しません: expected={expected}, actual={actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("数値評価に失敗しました（NaN / Inf 等）: {0}")]
    NumericalError(String),
}

/// 非制約実数空間上のパラメータベクトルに対する対数事後確率密度と勾配を評価するトレイト。
pub trait LogPosteriorBackend: Send + Sync {
    /// 非制約パラメータ空間の次元数。
    fn dim(&self) -> usize;

    /// 非制約位置 `position` における対数事後確率密度を返し、勾配を `grad` へ書き込む。
    fn logp_and_grad(&self, position: &[f64], grad: &mut [f64]) -> Result<f64, BackendError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bijector::eval_prior_unconstrained;
    use meridian_data::{SyntheticConfig, generate_synthetic_dataset};
    use meridian_model::{AdstockDecayType, Distribution, MediaEffectsDist, ModelSpec};

    #[test]
    fn bijector_priors_match_finite_diff() {
        let eps = 1e-6;
        let dists = [
            Distribution::Normal {
                loc: 0.3,
                scale: 2.5,
            },
            Distribution::HalfNormal { scale: 1.8 },
            Distribution::LogNormal {
                loc: 0.2,
                scale: 0.9,
            },
            Distribution::Uniform {
                low: 0.0,
                high: 1.0,
            },
            Distribution::TruncatedNormal {
                loc: 0.8,
                scale: 0.8,
                low: 0.1,
                high: 10.0,
            },
            Distribution::Beta {
                concentration1: 2.0,
                concentration0: 5.0,
            },
            Distribution::Gamma {
                concentration: 3.0,
                rate: 1.5,
            },
        ];
        for dist in dists {
            for &u in &[-1.3, 0.0, 0.7] {
                let ev = eval_prior_unconstrained(u, dist);
                let ep = eval_prior_unconstrained(u + eps, dist);
                let em = eval_prior_unconstrained(u - eps, dist);
                let fd_x = (ep.value - em.value) / (2.0 * eps);
                let fd_lp = (ep.logp_plus_logjac - em.logp_plus_logjac) / (2.0 * eps);
                assert!(
                    (ev.dx_du - fd_x).abs() < 1e-7,
                    "dx_du mismatch for {dist:?} at u={u}: {} vs {fd_x}",
                    ev.dx_du
                );
                assert!(
                    (ev.d_logp_du - fd_lp).abs() < 1e-7,
                    "d_logp_du mismatch for {dist:?} at u={u}: {} vs {fd_lp}",
                    ev.d_logp_du
                );
            }
        }
    }

    fn verify_backend_gradients(backend: &CpuF64Backend) {
        let dim = backend.dim();
        // 非ゼロの決定論的なテスト位置
        let position: Vec<f64> = (0..dim)
            .map(|i| 0.15 * ((i as f64) * 1.37).sin() - 0.1)
            .collect();
        let mut grad = vec![0.0; dim];
        let _logp = backend
            .logp_and_grad(&position, &mut grad)
            .expect("logp_and_grad");

        let eps = 1e-5;
        let mut scratch = vec![0.0; dim];
        let mut pos_perturbed = position.clone();

        for i in 0..dim {
            pos_perturbed[i] = position[i] + eps;
            let lp_p = backend
                .logp_and_grad(&pos_perturbed, &mut scratch)
                .expect("lp_p");
            pos_perturbed[i] = position[i] - eps;
            let lp_m = backend
                .logp_and_grad(&pos_perturbed, &mut scratch)
                .expect("lp_m");
            pos_perturbed[i] = position[i];

            let fd = (lp_p - lp_m) / (2.0 * eps);
            let denom = fd.abs().max(grad[i].abs()).max(1.0);
            let rel_err = (grad[i] - fd).abs() / denom;
            assert!(
                rel_err < 1e-5,
                "gradient mismatch at dim {i}/{dim}: analytic={}, fd={fd}, rel_err={rel_err}",
                grad[i]
            );
        }
    }

    #[test]
    fn cpu_f64_backend_gradients_multi_geo_variants() {
        let cfg = SyntheticConfig {
            n_geos: 3,
            n_times: 12,
            n_controls: 2,
            max_lag: 3,
            ..Default::default()
        };
        let ds = generate_synthetic_dataset(cfg).unwrap();

        for dist in [MediaEffectsDist::LogNormal, MediaEffectsDist::Normal] {
            for decay in [AdstockDecayType::Geometric, AdstockDecayType::Binomial] {
                for hill_before in [false, true] {
                    for unique_sigma in [false, true] {
                        let mut spec = ModelSpec {
                            max_lag: 3,
                            hill_before_adstock: hill_before,
                            unique_sigma_for_each_geo: unique_sigma,
                            media_effects_dist: dist,
                            adstock_decay_type: decay,
                            n_knots: Some(4),
                            ..Default::default()
                        };
                        // 非固定 slope も一部ケースで検証
                        if hill_before && unique_sigma {
                            spec.prior.slope_m = Distribution::LogNormal {
                                loc: 0.2,
                                scale: 0.4,
                            }
                            .into();
                        }
                        let backend = CpuF64Backend::new(&ds.input, spec, None).unwrap();
                        verify_backend_gradients(&backend);
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_f64_backend_gradients_national_model() {
        let cfg = SyntheticConfig {
            n_geos: 1,
            n_times: 16,
            n_controls: 1,
            max_lag: 4,
            ..Default::default()
        };
        let ds = generate_synthetic_dataset(cfg).unwrap();
        let spec = ModelSpec {
            max_lag: 4,
            ..Default::default()
        };
        let backend = CpuF64Backend::new(&ds.input, spec, None).unwrap();
        verify_backend_gradients(&backend);

        // constrain がエラーなく復元できることも確認
        let pos = vec![0.0; backend.dim()];
        let params = backend.constrain(&pos).unwrap();
        assert_eq!(params.tau_g, vec![0.0]);
        assert_eq!(params.roi_m.len(), 2);
    }

    #[test]
    fn cpu_f64_backend_gradients_with_rf_organic_and_non_media() {
        use meridian_data::Array3D;

        let cfg = SyntheticConfig {
            n_geos: 3,
            n_times: 14,
            n_controls: 1,
            max_lag: 3,
            ..Default::default()
        };
        let mut ds = generate_synthetic_dataset(cfg).unwrap();
        let g = ds.input.n_geos();
        let t = ds.input.n_times();

        // R&F チャネル（1 本）、オーガニック媒体（1 本）、非メディア施策（1 本）を追加
        let mut reach = Array3D::zeros(g, t, 1);
        let mut freq = Array3D::zeros(g, t, 1);
        let mut rf_spend = Array3D::zeros(g, t, 1);
        let mut organic = Array3D::zeros(g, t, 1);
        let mut non_media = Array3D::zeros(g, t, 1);
        for gi in 0..g {
            let pop = ds.input.population[gi];
            for ti in 0..t {
                let r_val = (0.3 + 0.1 * ((gi + ti) % 5) as f64) * pop;
                reach.set(gi, ti, 0, r_val);
                freq.set(gi, ti, 0, 1.5 + 0.4 * ((gi * 3 + ti) % 4) as f64);
                rf_spend.set(gi, ti, 0, r_val * 0.2);
                organic.set(gi, ti, 0, (0.2 + 0.05 * ((ti + 1) % 6) as f64) * pop);
                non_media.set(gi, ti, 0, ((ti as f64) * 0.5).cos());
            }
        }
        ds.input.rf_channels = vec!["youtube_rf".into()];
        ds.input.reach = Some(reach);
        ds.input.frequency = Some(freq);
        ds.input.rf_spend = Some(rf_spend);
        ds.input.organic_media_channels = vec!["organic_search".into()];
        ds.input.organic_media = Some(organic);
        ds.input.non_media_treatments = vec!["price_promo".into()];
        ds.input.non_media_data = Some(non_media);
        ds.input.validate().expect("extended input valid");

        for dist in [MediaEffectsDist::LogNormal, MediaEffectsDist::Normal] {
            for decay in [AdstockDecayType::Geometric, AdstockDecayType::Binomial] {
                let spec = ModelSpec {
                    max_lag: 3,
                    unique_sigma_for_each_geo: true,
                    media_effects_dist: dist,
                    adstock_decay_type: decay,
                    n_knots: Some(4),
                    ..Default::default()
                };
                let backend = CpuF64Backend::new(&ds.input, spec, None).unwrap();
                verify_backend_gradients(&backend);

                let pos = vec![0.05; backend.dim()];
                let params = backend.constrain(&pos).unwrap();
                assert_eq!(params.roi_rf.len(), 1);
                assert_eq!(params.beta_om.len(), 1);
                assert_eq!(params.gamma_n.len(), 1);
                assert_eq!(params.sigma.len(), g);
            }
        }
    }

    #[test]
    fn cpu_f64_backend_gradients_coefficient_per_channel_baseline_holdout() {
        use meridian_model::{PriorParam, PriorType};

        let cfg = SyntheticConfig {
            n_geos: 3,
            n_times: 12,
            n_controls: 1,
            max_lag: 3,
            ..Default::default()
        };
        let ds = generate_synthetic_dataset(cfg).unwrap();
        let g = ds.input.n_geos();
        let t = ds.input.n_times();

        // 末尾 2 週をホールドアウト
        let mut holdout_mask = vec![false; g * t];
        for gi in 0..g {
            holdout_mask[gi * t + (t - 2)] = true;
            holdout_mask[gi * t + (t - 1)] = true;
        }

        for dist in [MediaEffectsDist::LogNormal, MediaEffectsDist::Normal] {
            let mut spec = ModelSpec {
                max_lag: 3,
                media_effects_dist: dist,
                media_prior_type: PriorType::Coefficient,
                baseline_geo: Some(1),
                knot_positions: Some(vec![0, 5, 11]),
                holdout_mask: Some(holdout_mask.clone()),
                ..Default::default()
            };
            spec.prior.beta_m = PriorParam::PerElement(vec![
                Distribution::Gamma {
                    concentration: 2.0,
                    rate: 1.0,
                },
                Distribution::HalfNormal { scale: 3.0 },
            ]);
            spec.prior.alpha_m = PriorParam::PerElement(vec![
                Distribution::Beta {
                    concentration1: 2.0,
                    concentration0: 3.0,
                },
                Distribution::Uniform {
                    low: 0.0,
                    high: 1.0,
                },
            ]);

            let backend = CpuF64Backend::new(&ds.input, spec, None).unwrap();
            verify_backend_gradients(&backend);

            let pos = vec![0.1; backend.dim()];
            let params = backend.constrain(&pos).unwrap();
            assert_eq!(params.tau_g[1], 0.0);
            assert_ne!(params.tau_g[0], 0.0);
            assert!(params.roi_m.iter().all(|&r| r.is_finite()));
        }
    }
}
