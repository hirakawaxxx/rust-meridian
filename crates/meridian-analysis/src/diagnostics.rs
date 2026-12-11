//! MCMC 収束診断（Split-R-hat および Geyer 初期正数列に基づく有効サンプルサイズ ESS）。

use meridian_backend::ConstrainedParams;
use serde::{Deserialize, Serialize};

/// 事後サンプルの要約統計量。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SummaryStats {
    pub mean: f64,
    pub std: f64,
    pub q05: f64,
    pub median: f64,
    pub q95: f64,
}

impl SummaryStats {
    /// サンプルスライスから平均・標準偏差・分位点（5% / 50% / 95%）を計算する。
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self {
                mean: f64::NAN,
                std: f64::NAN,
                q05: f64::NAN,
                median: f64::NAN,
                q95: f64::NAN,
            };
        }
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        Self {
            mean,
            std: var.sqrt(),
            q05: quantile_sorted(&sorted, 0.05),
            median: quantile_sorted(&sorted, 0.50),
            q95: quantile_sorted(&sorted, 0.95),
        }
    }
}

/// ソート済みスライスから線形補間で分位点 `q in [0, 1]` を求める。
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// 1 パラメータの収束診断結果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterDiagnostics {
    pub name: String,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub summary: SummaryStats,
}

/// モデル全体の収束診断レポート。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDiagnostics {
    pub n_chains: usize,
    pub n_draws_per_chain: usize,
    pub total_divergences: usize,
    pub max_r_hat: f64,
    /// `max_r_hat` を記録したパラメータ名（`mmm-studio` 診断出力互換）。
    pub max_r_hat_parameter: Option<String>,
    pub min_ess_bulk: f64,
    pub parameters: Vec<ParameterDiagnostics>,
}

impl ModelDiagnostics {
    /// すべての主要パラメータが `r_hat <= threshold` を満たすかを判定する。
    pub fn is_converged(&self, r_hat_threshold: f64) -> bool {
        self.max_r_hat.is_finite() && self.max_r_hat <= r_hat_threshold
    }

    /// 収束判定ステータス文字列（`"PASS"` / `"FAIL"`、`mmm-studio` 互換）。
    pub fn status(&self, r_hat_threshold: f64) -> &'static str {
        if self.is_converged(r_hat_threshold) {
            "PASS"
        } else {
            "FAIL"
        }
    }
}

/// 複数チェーンの 1 次元トレース（`chains[c][d]`）から Split-R-hat と ESS を計算する。
///
/// 各チェーンを前半・後半の 2 本に分割（計 `2 * C` 本、各長さ `n = N / 2`）して評価する。
pub fn compute_split_rhat_and_ess(chains: &[Vec<f64>]) -> (f64, f64) {
    if chains.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let min_len = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let half = min_len / 2;
    if half < 2 {
        return (f64::NAN, f64::NAN);
    }

    // 各チェーンを前半・後半に分割
    let mut split_chains: Vec<&[f64]> = Vec::with_capacity(chains.len() * 2);
    for ch in chains {
        split_chains.push(&ch[..half]);
        split_chains.push(&ch[half..2 * half]);
    }

    let m = split_chains.len() as f64;
    let n = half as f64;

    // 各分割チェーンの平均と不偏分散
    let mut means = Vec::with_capacity(split_chains.len());
    let mut vars = Vec::with_capacity(split_chains.len());
    for sc in &split_chains {
        let mean = sc.iter().sum::<f64>() / n;
        let var = sc.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        means.push(mean);
        vars.push(var);
    }

    let grand_mean = means.iter().sum::<f64>() / m;
    let w = vars.iter().sum::<f64>() / m;
    if w <= 0.0 {
        // 全サンプル定数
        return (1.0, m * n);
    }

    let b = if split_chains.len() > 1 {
        n * means
            .iter()
            .map(|&cm| (cm - grand_mean).powi(2))
            .sum::<f64>()
            / (m - 1.0)
    } else {
        0.0
    };

    let var_hat_plus = ((n - 1.0) / n) * w + (1.0 / n) * b;
    let r_hat = (var_hat_plus / w).sqrt();

    // ESS（Geyer の初期正数列・単調クリップ付き）
    let max_lag = half.saturating_sub(1);
    let mut rho = Vec::with_capacity(max_lag + 1);
    rho.push(1.0);

    for lag in 1..=max_lag {
        let mut mean_acov = 0.0;
        for (sc, &cm) in split_chains.iter().zip(means.iter()) {
            let mut sum = 0.0;
            for i in 0..(half - lag) {
                sum += (sc[i] - cm) * (sc[i + lag] - cm);
            }
            // 標準的なバイアス付き自己共分散推定量（1/n 除算）
            mean_acov += sum / n;
        }
        mean_acov /= m;
        let r_k = 1.0 - (w - mean_acov) / var_hat_plus;
        rho.push(r_k);
    }

    // 隣接ペア P_t = rho[2t] + rho[2t+1] を正かつ単調非増加の範囲で加算
    let mut p_sum = 0.0;
    let mut prev_pair = f64::INFINITY;
    let mut t = 0usize;
    while 2 * t + 1 < rho.len() {
        let pair = rho[2 * t] + rho[2 * t + 1];
        if pair <= 0.0 {
            break;
        }
        let clipped = pair.min(prev_pair);
        p_sum += clipped;
        prev_pair = clipped;
        t += 1;
    }

    let tau_hat = (-1.0 + 2.0 * p_sum).max(1.0 / (m * n));
    let ess = ((m * n) / tau_hat).clamp(1.0, m * n);

    (r_hat, ess)
}

/// 復元済みパラメータトレースから、主要パラメータ全体の収束診断を集計する。
pub fn diagnose_posterior(
    constrained_chains: &[Vec<ConstrainedParams>],
    media_channel_names: &[String],
    control_names: &[String],
    total_divergences: usize,
) -> ModelDiagnostics {
    let n_chains = constrained_chains.len();
    let n_draws_per_chain = constrained_chains.first().map(|c| c.len()).unwrap_or(0);

    let mut parameters = Vec::new();
    if n_chains == 0 || n_draws_per_chain == 0 {
        return ModelDiagnostics {
            n_chains,
            n_draws_per_chain,
            total_divergences,
            max_r_hat: f64::NAN,
            max_r_hat_parameter: None,
            min_ess_bulk: f64::NAN,
            parameters,
        };
    }

    let sample0 = &constrained_chains[0][0];

    let mut push_param = |name: String, extractor: &dyn Fn(&ConstrainedParams) -> f64| {
        let per_chain: Vec<Vec<f64>> = constrained_chains
            .iter()
            .map(|ch| ch.iter().map(extractor).collect())
            .collect();
        let flat: Vec<f64> = per_chain.iter().flatten().copied().collect();
        let (r_hat, ess_bulk) = compute_split_rhat_and_ess(&per_chain);
        parameters.push(ParameterDiagnostics {
            name,
            r_hat,
            ess_bulk,
            summary: SummaryStats::from_samples(&flat),
        });
    };

    for (mi, ch_name) in media_channel_names.iter().enumerate() {
        push_param(format!("roi[{ch_name}]"), &|p| p.roi_m[mi]);
        push_param(format!("alpha[{ch_name}]"), &|p| p.alpha_m[mi]);
        push_param(format!("ec[{ch_name}]"), &|p| p.ec_m[mi]);
        if sample0.tau_g.len() > 1 {
            push_param(format!("eta[{ch_name}]"), &|p| p.eta_m[mi]);
        }
    }

    for (ci, ctrl_name) in control_names.iter().enumerate() {
        push_param(format!("gamma[{ctrl_name}]"), &|p| p.gamma_c[ci]);
        if sample0.tau_g.len() > 1 && ci < sample0.xi_c.len() {
            push_param(format!("xi_c[{ctrl_name}]"), &|p| p.xi_c[ci]);
        }
    }

    for ri in 0..sample0.roi_rf.len() {
        push_param(format!("roi_rf[{ri}]"), &|p| p.roi_rf[ri]);
        push_param(format!("alpha_rf[{ri}]"), &|p| p.alpha_rf[ri]);
        push_param(format!("ec_rf[{ri}]"), &|p| p.ec_rf[ri]);
    }

    for oi in 0..sample0.beta_om.len() {
        push_param(format!("beta_om[{oi}]"), &|p| p.beta_om[oi]);
        push_param(format!("alpha_om[{oi}]"), &|p| p.alpha_om[oi]);
    }

    for ni in 0..sample0.gamma_n.len() {
        push_param(format!("gamma_n[{ni}]"), &|p| p.gamma_n[ni]);
        if sample0.tau_g.len() > 1 && ni < sample0.xi_n.len() {
            push_param(format!("xi_n[{ni}]"), &|p| p.xi_n[ni]);
        }
    }

    for si in 0..sample0.sigma.len() {
        let label = if sample0.sigma.len() == 1 {
            "sigma".to_string()
        } else {
            format!("sigma[{si}]")
        };
        push_param(label, &|p| p.sigma[si]);
    }

    let mut max_r_hat = 0.0_f64;
    let mut max_r_hat_parameter: Option<String> = None;
    for p in &parameters {
        if p.r_hat.is_finite() && p.r_hat > max_r_hat {
            max_r_hat = p.r_hat;
            max_r_hat_parameter = Some(p.name.clone());
        }
    }
    let min_ess_bulk = parameters
        .iter()
        .map(|p| p.ess_bulk)
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);

    ModelDiagnostics {
        n_chains,
        n_draws_per_chain,
        total_divergences,
        max_r_hat: if max_r_hat_parameter.is_some() {
            max_r_hat
        } else {
            f64::NAN
        },
        max_r_hat_parameter,
        min_ess_bulk: if min_ess_bulk.is_infinite() {
            f64::NAN
        } else {
            min_ess_bulk
        },
        parameters,
    }
}
