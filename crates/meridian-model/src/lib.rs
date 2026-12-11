//! Meridian のモデル仕様（ModelSpec）・事前分布（PriorDistribution）・変換関数を定義するクレート。

pub mod knots;
pub mod prior;
pub mod spec_parser;
pub mod transforms;

pub use knots::KnotBasis;
pub use prior::{Distribution, PriorDistribution, PriorParam};
pub use transforms::{
    MediaTransformOutput, adstock_weights_and_grad, adstock_weights_and_grad_into,
    adstock_weights_into, apply_adstock_1d, apply_adstock_1d_values_into, hill_and_grads,
    hill_and_grads_fast, hill_value, transform_media_1d, transform_media_1d_into, transform_rf_1d,
    transform_rf_1d_into,
};

use serde::{Deserialize, Serialize};

/// アドストック減衰関数の種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AdstockDecayType {
    /// 幾何減衰: w(s; alpha) = alpha^s
    #[default]
    Geometric,
    /// 二項減衰: w(s; alpha) = (1 - s / (1 + L))^(1/alpha - 1)
    Binomial,
}

/// 地域別メディア効果の分布種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MediaEffectsDist {
    /// 対数正規分布（既定）: beta_{g,m} = exp(beta_m + eta_m * Z_{g,m})
    #[default]
    LogNormal,
    /// 正規分布: beta_{g,m} = beta_m + eta_m * Z_{g,m}
    Normal,
}

/// メディア効果の事前分布パラメータ化方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PriorType {
    /// ROI に事前分布を置き、係数 `beta_m` を決定論的に逆算する（既定）。
    #[default]
    Roi,
    /// 係数 `beta_m` へ直接事前分布を置く。
    Coefficient,
}

/// Meridian のモデル仕様。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    /// アドストックの最大遅延期間 L（既定 8）。
    pub max_lag: usize,
    /// ヒル飽和関数をアドストックより先に適用するか（既定 false）。
    pub hill_before_adstock: bool,
    /// 地域ごとに独立した残差標準偏差 sigma_g を持つか（既定 false）。
    pub unique_sigma_for_each_geo: bool,
    /// 地域別メディア効果の分布種別（既定 LogNormal）。
    pub media_effects_dist: MediaEffectsDist,
    /// 既定のアドストック減衰種別（既定 Geometric）。
    pub adstock_decay_type: AdstockDecayType,
    /// 通常有料メディアの事前分布方式（既定 Roi）。
    #[serde(default)]
    pub media_prior_type: PriorType,
    /// 有料 R&F チャネルの事前分布方式（既定 Roi）。
    #[serde(default)]
    pub rf_prior_type: PriorType,
    /// 基準地域（`tau_g = 0` に固定する地域インデックス、既定 `None` = 0 番地域）。
    #[serde(default)]
    pub baseline_geo: Option<usize>,
    /// 時間ノット数。`None` の場合は Meridian 既定（単一地域=1、複数地域=T）。
    pub n_knots: Option<usize>,
    /// 具体的なノット配置時点インデックス配列（指定時は `n_knots` より優先）。
    #[serde(default)]
    pub knot_positions: Option<Vec<usize>>,
    /// ホールドアウトマスク（行優先 `G * T`、`true` のセルは尤度計算から除外）。
    #[serde(default)]
    pub holdout_mask: Option<Vec<bool>>,
    /// 事前分布定義。
    pub prior: PriorDistribution,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            max_lag: 8,
            hill_before_adstock: false,
            unique_sigma_for_each_geo: false,
            media_effects_dist: MediaEffectsDist::LogNormal,
            adstock_decay_type: AdstockDecayType::Geometric,
            media_prior_type: PriorType::Roi,
            rf_prior_type: PriorType::Roi,
            baseline_geo: None,
            n_knots: None,
            knot_positions: None,
            holdout_mask: None,
            prior: PriorDistribution::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adstock_weights_and_grad_match_finite_diff() {
        let eps = 1e-6;
        for decay in [AdstockDecayType::Geometric, AdstockDecayType::Binomial] {
            for &alpha in &[0.2, 0.5, 0.8] {
                let (w, dw) = adstock_weights_and_grad(alpha, 6, decay);
                let sum_w: f64 = w.iter().sum();
                assert!((sum_w - 1.0).abs() < 1e-12);

                let (wp, _) = adstock_weights_and_grad(alpha + eps, 6, decay);
                let (wm, _) = adstock_weights_and_grad(alpha - eps, 6, decay);
                for s in 0..=6 {
                    let fd = (wp[s] - wm[s]) / (2.0 * eps);
                    assert!(
                        (dw[s] - fd).abs() < 1e-7,
                        "decay={decay:?}, alpha={alpha}, lag={s}: analytic={} vs fd={fd}",
                        dw[s]
                    );
                }
            }
        }
    }

    #[test]
    fn hill_and_transform_media_grads_match_finite_diff() {
        let x = vec![0.0, 0.5, 1.2, 0.0, 2.5, 1.8, 0.9, 1.4, 3.1, 0.7];
        let n_times = 8;
        let eps = 1e-6;
        let alpha = 0.45;
        let ec = 1.1;
        let slope = 1.35;

        for decay in [AdstockDecayType::Geometric, AdstockDecayType::Binomial] {
            for hill_before in [false, true] {
                let out = transform_media_1d(&x, n_times, alpha, ec, slope, 4, decay, hill_before);

                let out_ap =
                    transform_media_1d(&x, n_times, alpha + eps, ec, slope, 4, decay, hill_before);
                let out_am =
                    transform_media_1d(&x, n_times, alpha - eps, ec, slope, 4, decay, hill_before);

                let out_ep =
                    transform_media_1d(&x, n_times, alpha, ec + eps, slope, 4, decay, hill_before);
                let out_em =
                    transform_media_1d(&x, n_times, alpha, ec - eps, slope, 4, decay, hill_before);

                let out_sp =
                    transform_media_1d(&x, n_times, alpha, ec, slope + eps, 4, decay, hill_before);
                let out_sm =
                    transform_media_1d(&x, n_times, alpha, ec, slope - eps, 4, decay, hill_before);

                for t in 0..n_times {
                    let fd_a = (out_ap.values[t] - out_am.values[t]) / (2.0 * eps);
                    let fd_e = (out_ep.values[t] - out_em.values[t]) / (2.0 * eps);
                    let fd_s = (out_sp.values[t] - out_sm.values[t]) / (2.0 * eps);

                    assert!(
                        (out.d_alpha[t] - fd_a).abs() < 1e-7,
                        "d_alpha mismatch (decay={decay:?}, hill_before={hill_before}, t={t}): {} vs {fd_a}",
                        out.d_alpha[t]
                    );
                    assert!(
                        (out.d_ec[t] - fd_e).abs() < 1e-7,
                        "d_ec mismatch (decay={decay:?}, hill_before={hill_before}, t={t}): {} vs {fd_e}",
                        out.d_ec[t]
                    );
                    assert!(
                        (out.d_slope[t] - fd_s).abs() < 1e-7,
                        "d_slope mismatch (decay={decay:?}, hill_before={hill_before}, t={t}): {} vs {fd_s}",
                        out.d_slope[t]
                    );
                }
            }
        }
    }

    #[test]
    fn knot_basis_interpolation_and_backprop() {
        let basis = KnotBasis::from_n_knots(5, 3);
        // knots at [0.0, 2.0, 4.0]
        assert_eq!(basis.knot_positions, vec![0.0, 2.0, 4.0]);
        let b = vec![1.0, 3.0, 2.0];
        let mu = basis.interpolate(&b);
        assert_eq!(mu, vec![1.0, 2.0, 3.0, 2.5, 2.0]);

        // 内積の転置整合性: <grad_mu, W b> == <W^T grad_mu, b>
        let grad_mu = vec![0.5, -1.0, 2.0, 0.25, -0.75];
        let mut grad_b = vec![0.0; 3];
        basis.backprop_add(&grad_mu, &mut grad_b);

        let lhs: f64 = grad_mu.iter().zip(mu.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = grad_b.iter().zip(b.iter()).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-12);

        // 既定ノット数の確認
        assert_eq!(KnotBasis::default_for(1, 10).n_knots(), 1);
        assert_eq!(KnotBasis::default_for(5, 10).n_knots(), 10);
    }

    #[test]
    fn rf_transform_grads_match_finite_diff() {
        let reach = vec![0.0, 0.8, 1.5, 1.1, 0.0, 2.0, 1.4, 0.9];
        let freq = vec![0.0, 2.1, 3.5, 1.8, 2.0, 4.2, 2.7, 1.5];
        let n_times = 6;
        let eps = 1e-6;
        let alpha = 0.55;
        let ec = 2.4;
        let slope = 1.8;

        for decay in [AdstockDecayType::Geometric, AdstockDecayType::Binomial] {
            let out = transform_rf_1d(&reach, &freq, n_times, alpha, ec, slope, 3, decay);
            let out_ap = transform_rf_1d(&reach, &freq, n_times, alpha + eps, ec, slope, 3, decay);
            let out_am = transform_rf_1d(&reach, &freq, n_times, alpha - eps, ec, slope, 3, decay);
            let out_ep = transform_rf_1d(&reach, &freq, n_times, alpha, ec + eps, slope, 3, decay);
            let out_em = transform_rf_1d(&reach, &freq, n_times, alpha, ec - eps, slope, 3, decay);
            let out_sp = transform_rf_1d(&reach, &freq, n_times, alpha, ec, slope + eps, 3, decay);
            let out_sm = transform_rf_1d(&reach, &freq, n_times, alpha, ec, slope - eps, 3, decay);

            for t in 0..n_times {
                let fd_a = (out_ap.values[t] - out_am.values[t]) / (2.0 * eps);
                let fd_e = (out_ep.values[t] - out_em.values[t]) / (2.0 * eps);
                let fd_s = (out_sp.values[t] - out_sm.values[t]) / (2.0 * eps);
                assert!((out.d_alpha[t] - fd_a).abs() < 1e-7);
                assert!((out.d_ec[t] - fd_e).abs() < 1e-7);
                assert!((out.d_slope[t] - fd_s).abs() < 1e-7);
            }
        }
    }
}
