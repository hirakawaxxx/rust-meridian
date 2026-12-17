//! 非制約実数空間 `u in R` から各事前分布の制約空間への双射変換と、
//! 対数事前確率密度 + 対数ヤコビアン行列式およびその `u` に関する解析微分。

use meridian_model::Distribution;

/// 1 スカラーパラメータの双射変換・対数事前確率評価結果。
#[derive(Debug, Clone, Copy)]
pub struct PriorEval {
    /// 制約空間上の値 `x(u)`。
    pub value: f64,
    /// 変換の微分 `dx / du`（尤度勾配 `dL/dx` を `dL/du` へ変換する係数）。
    pub dx_du: f64,
    /// `log p(x(u)) + log |dx/du|`（正規化定数は省略）。
    pub logp_plus_logjac: f64,
    /// `d/du [log p(x(u)) + log |dx/du|]`。
    pub d_logp_du: f64,
}

#[inline]
fn sigmoid(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let eu = u.exp();
        eu / (1.0 + eu)
    }
}

/// `softplus(x) = ln(1 + exp(x))` をオーバーフローなしで計算する。
#[inline]
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// `log(sigmoid(u)) + log(1 - sigmoid(u)) = -softplus(-u) - softplus(u)` をオーバーフローなしで計算する。
#[inline]
fn log_sigmoid_deriv(u: f64) -> f64 {
    let abs_u = u.abs();
    -abs_u - 2.0 * (-abs_u).exp().ln_1p()
}

/// 非制約値 `u` と事前分布 `dist` から、制約値 `x(u)`、ヤコビアン込み対数事前確率、および微分を計算する。
#[inline]
pub fn eval_prior_unconstrained(u: f64, dist: Distribution) -> PriorEval {
    match dist {
        Distribution::Normal { loc, scale } => {
            let inv_var = 1.0 / (scale * scale);
            let diff = u - loc;
            PriorEval {
                value: u,
                dx_du: 1.0,
                logp_plus_logjac: -0.5 * diff * diff * inv_var,
                d_logp_du: -diff * inv_var,
            }
        }
        Distribution::HalfNormal { scale } => {
            let x = u.exp();
            let inv_var = 1.0 / (scale * scale);
            // log p(x) + log |dx/du| = -0.5 * x^2 / scale^2 + u
            // d/du = -(x^2 / scale^2) + 1
            let x2_inv_var = x * x * inv_var;
            PriorEval {
                value: x,
                dx_du: x,
                logp_plus_logjac: -0.5 * x2_inv_var + u,
                d_logp_du: -x2_inv_var + 1.0,
            }
        }
        Distribution::LogNormal { loc, scale } => {
            let x = u.exp();
            let inv_var = 1.0 / (scale * scale);
            let diff = u - loc;
            // log p(x) = -u - 0.5 * ((u - loc)/scale)^2, log|dx/du| = +u が相殺
            PriorEval {
                value: x,
                dx_du: x,
                logp_plus_logjac: -0.5 * diff * diff * inv_var,
                d_logp_du: -diff * inv_var,
            }
        }
        Distribution::Uniform { low, high } => {
            let s = sigmoid(u);
            let width = high - low;
            let x = low + width * s;
            let dx_du = width * s * (1.0 - s);
            PriorEval {
                value: x,
                dx_du,
                logp_plus_logjac: log_sigmoid_deriv(u),
                d_logp_du: 1.0 - 2.0 * s,
            }
        }
        Distribution::TruncatedNormal {
            loc,
            scale,
            low,
            high,
        } => {
            let s = sigmoid(u);
            let width = high - low;
            let x = low + width * s;
            let dx_du = width * s * (1.0 - s);
            let inv_var = 1.0 / (scale * scale);
            let diff = x - loc;
            let logp = -0.5 * diff * diff * inv_var + log_sigmoid_deriv(u);
            let d_logp_du = (-diff * inv_var) * dx_du + (1.0 - 2.0 * s);
            PriorEval {
                value: x,
                dx_du,
                logp_plus_logjac: logp,
                d_logp_du,
            }
        }
        Distribution::Beta {
            concentration1,
            concentration0,
        } => {
            let s = sigmoid(u);
            let dx_du = s * (1.0 - s);
            // log p(s) + log|ds/du| = a * log(s) + b * log(1-s) = -a * softplus(-u) - b * softplus(u)
            let logp = -concentration1 * softplus(-u) - concentration0 * softplus(u);
            let d_logp_du = concentration1 - (concentration1 + concentration0) * s;
            PriorEval {
                value: s,
                dx_du,
                logp_plus_logjac: logp,
                d_logp_du,
            }
        }
        Distribution::Gamma {
            concentration,
            rate,
        } => {
            let x = u.exp();
            // log p(x) + log|dx/du| = (k - 1) * u - rate * x + u = k * u - rate * x
            let logp = concentration * u - rate * x;
            let d_logp_du = concentration - rate * x;
            PriorEval {
                value: x,
                dx_du: x,
                logp_plus_logjac: logp,
                d_logp_du,
            }
        }
        Distribution::Deterministic { value } => PriorEval {
            value,
            dx_du: 0.0,
            logp_plus_logjac: 0.0,
            d_logp_du: 0.0,
        },
    }
}

/// 制約空間上の値 `x` のみを取り出す軽量ヘルパー。
#[inline]
pub fn unconstrained_to_constrained(u: f64, dist: Distribution) -> f64 {
    eval_prior_unconstrained(u, dist).value
}

/// `position[idx]` の事前分布を評価し、対数密度を `logp` に、勾配を `grad[idx]` に加算する。
///
/// `Deterministic` はパラメータ枠を持たないため、位置を読まず何も加算しない。
#[inline]
pub fn accumulate_prior(
    position: &[f64],
    idx: usize,
    dist: Distribution,
    logp: &mut f64,
    grad: &mut [f64],
) -> PriorEval {
    if let Distribution::Deterministic { value } = dist {
        return PriorEval {
            value,
            dx_du: 0.0,
            logp_plus_logjac: 0.0,
            d_logp_du: 0.0,
        };
    }
    let ev = eval_prior_unconstrained(position[idx], dist);
    *logp += ev.logp_plus_logjac;
    grad[idx] += ev.d_logp_du;
    ev
}
