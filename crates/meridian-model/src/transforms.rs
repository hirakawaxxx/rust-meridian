//! アドストック（幾何減衰・二項減衰）およびヒル飽和関数の順伝播と解析微分。

use crate::AdstockDecayType;

/// アドストックの正規化重み `w_norm[s]` と、`alpha` に関する微分 `dw_norm_dalpha[s]` を計算する。
///
/// 返り値は `(weights, dweights_dalpha)`（どちらも長さ `max_lag + 1`）。
pub fn adstock_weights_and_grad(
    alpha: f64,
    max_lag: usize,
    decay_type: AdstockDecayType,
) -> (Vec<f64>, Vec<f64>) {
    let n = max_lag + 1;
    let mut raw = vec![0.0; n];
    let mut draw = vec![0.0; n];

    match decay_type {
        AdstockDecayType::Geometric => {
            raw[0] = 1.0;
            draw[0] = 0.0;
            for s in 1..n {
                raw[s] = alpha.powi(s as i32);
                draw[s] = (s as f64) * alpha.powi((s as i32) - 1);
            }
        }
        AdstockDecayType::Binomial => {
            // w(s; alpha) = (1 - s / (1 + L))^(1/alpha - 1)
            // dw/dalpha = w * ln(base) * (-1 / alpha^2)
            let denom = (max_lag + 1) as f64;
            let exponent = 1.0 / alpha - 1.0;
            let dexp_dalpha = -1.0 / (alpha * alpha);
            raw[0] = 1.0;
            draw[0] = 0.0;
            for s in 1..n {
                let base = 1.0 - (s as f64) / denom;
                let w = base.powf(exponent);
                raw[s] = w;
                draw[s] = w * base.ln() * dexp_dalpha;
            }
        }
    }

    let sum_w: f64 = raw.iter().sum();
    let sum_dw: f64 = draw.iter().sum();
    let inv_sum = 1.0 / sum_w;
    let inv_sum_sq = inv_sum * inv_sum;

    let mut norm = vec![0.0; n];
    let mut dnorm = vec![0.0; n];
    for s in 0..n {
        norm[s] = raw[s] * inv_sum;
        // d(raw / sum) / dalpha = (draw * sum - raw * sum_dw) / sum^2
        dnorm[s] = (draw[s] * sum_w - raw[s] * sum_dw) * inv_sum_sq;
    }
    (norm, dnorm)
}

/// 1 次元時系列 `x`（長さ `T_m`）に対し、末尾 `n_times`（`T <= T_m`）期間の
/// アドストック出力 `y` と `dy/dalpha` を計算する。
pub fn apply_adstock_1d(
    x: &[f64],
    n_times: usize,
    alpha: f64,
    max_lag: usize,
    decay_type: AdstockDecayType,
) -> (Vec<f64>, Vec<f64>) {
    let tm = x.len();
    debug_assert!(tm >= n_times);
    let lag_offset = tm - n_times;
    let (w, dw) = adstock_weights_and_grad(alpha, max_lag, decay_type);

    let mut out = vec![0.0; n_times];
    let mut dout_dalpha = vec![0.0; n_times];

    for t in 0..n_times {
        let src_t = lag_offset + t;
        let max_s = max_lag.min(src_t);
        let mut acc = 0.0;
        let mut dacc = 0.0;
        for s in 0..=max_s {
            let xv = x[src_t - s];
            acc += w[s] * xv;
            dacc += dw[s] * xv;
        }
        out[t] = acc;
        dout_dalpha[t] = dacc;
    }

    (out, dout_dalpha)
}

/// 勾配不要な推論後処理（分析・応答グリッド最適化）向けに、正規化アドストック重みのみを
/// 既存バッファ `out_weights`（長さ `max_lag + 1`）へ書き込む。
pub fn adstock_weights_into(
    alpha: f64,
    max_lag: usize,
    decay_type: AdstockDecayType,
    out_weights: &mut [f64],
) {
    let n = max_lag + 1;
    debug_assert!(out_weights.len() >= n);
    out_weights[0] = 1.0;
    let mut sum_w = 1.0;

    match decay_type {
        AdstockDecayType::Geometric => {
            let mut pow = 1.0;
            for w in out_weights.iter_mut().take(n).skip(1) {
                pow *= alpha;
                *w = pow;
                sum_w += pow;
            }
        }
        AdstockDecayType::Binomial => {
            let denom = (max_lag + 1) as f64;
            let exponent = 1.0 / alpha - 1.0;
            for (s, w) in out_weights.iter_mut().enumerate().take(n).skip(1) {
                let base = 1.0 - (s as f64) / denom;
                let val = base.powf(exponent);
                *w = val;
                sum_w += val;
            }
        }
    }

    let inv_sum = 1.0 / sum_w;
    for w in out_weights.iter_mut().take(n) {
        *w *= inv_sum;
    }
}

/// 勾配不要な用途向けに、アドストック出力のみを `out`（長さ `n_times`）へ書き込む。
pub fn apply_adstock_1d_values_into(
    x: &[f64],
    n_times: usize,
    weights: &[f64],
    max_lag: usize,
    out: &mut [f64],
) {
    let tm = x.len();
    debug_assert!(tm >= n_times);
    debug_assert!(out.len() >= n_times);
    let lag_offset = tm - n_times;
    let t_full = max_lag.saturating_sub(lag_offset).min(n_times);

    for t in 0..t_full {
        let src_t = lag_offset + t;
        let max_s = max_lag.min(src_t);
        let mut acc = 0.0;
        for (s, &w) in weights.iter().enumerate().take(max_s + 1) {
            acc += w * x[src_t - s];
        }
        out[t] = acc;
    }

    let mut t = t_full;
    while t + 4 <= n_times {
        let src0 = lag_offset + t;
        let mut acc = [0.0f64; 4];
        for (s, &w) in weights.iter().enumerate().take(max_lag + 1) {
            let xs = &x[src0 - s..src0 - s + 4];
            for k in 0..4 {
                acc[k] += w * xs[k];
            }
        }
        out[t..t + 4].copy_from_slice(&acc);
        t += 4;
    }

    while t < n_times {
        let src_t = lag_offset + t;
        let mut acc = 0.0;
        for (s, &w) in weights.iter().enumerate().take(max_lag + 1) {
            acc += w * x[src_t - s];
        }
        out[t] = acc;
        t += 1;
    }
}

/// ヒル飽和関数の値のみを高速計算する（`slope == 1.0` の既定ケースを特化最適化）。
#[inline]
pub fn hill_value(q: f64, ec: f64, slope: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if (slope - 1.0).abs() < f64::EPSILON {
        // 1 / (1 + ec / q) = q / (q + ec)（exp/ln 不要）
        q / (q + ec)
    } else {
        1.0 / (1.0 + (-slope * (q / ec).ln()).exp())
    }
}

/// アドストックの正規化重みと `alpha` 微分を既存バッファへ書き込む（ゼロアロケーション）。
pub fn adstock_weights_and_grad_into(
    alpha: f64,
    max_lag: usize,
    decay_type: AdstockDecayType,
    out_w: &mut [f64],
    out_dw: &mut [f64],
) {
    let n = max_lag + 1;
    debug_assert!(out_w.len() >= n && out_dw.len() >= n);
    out_w[0] = 1.0;
    out_dw[0] = 0.0;
    let mut sum_w = 1.0;
    let mut sum_dw = 0.0;

    match decay_type {
        AdstockDecayType::Geometric => {
            let mut pow_prev = 1.0;
            for s in 1..n {
                let pow = pow_prev * alpha;
                let dw = (s as f64) * pow_prev;
                out_w[s] = pow;
                out_dw[s] = dw;
                sum_w += pow;
                sum_dw += dw;
                pow_prev = pow;
            }
        }
        AdstockDecayType::Binomial => {
            let denom = (max_lag + 1) as f64;
            let exponent = 1.0 / alpha - 1.0;
            let dexp_dalpha = -1.0 / (alpha * alpha);
            for s in 1..n {
                let base = 1.0 - (s as f64) / denom;
                let w = base.powf(exponent);
                let dw = w * base.ln() * dexp_dalpha;
                out_w[s] = w;
                out_dw[s] = dw;
                sum_w += w;
                sum_dw += dw;
            }
        }
    }

    let inv_sum = 1.0 / sum_w;
    let inv_sum_sq = inv_sum * inv_sum;
    for s in 0..n {
        let rw = out_w[s];
        let rdw = out_dw[s];
        out_w[s] = rw * inv_sum;
        out_dw[s] = (rdw * sum_w - rw * sum_dw) * inv_sum_sq;
    }
}

/// ヒル飽和関数の値と `(d/dq, d/dec, d/dslope)` を計算する。
/// `need_slope_grad == false` かつ `slope == 1.0` の既定ケースでは `exp`/`ln` を一切呼ばずに計算する。
#[inline]
pub fn hill_and_grads_fast(
    q: f64,
    ec: f64,
    slope: f64,
    need_slope_grad: bool,
) -> (f64, f64, f64, f64) {
    if q <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    if (slope - 1.0).abs() < f64::EPSILON {
        let denom = q + ec;
        let inv_d = 1.0 / denom;
        let inv_d2 = inv_d * inv_d;
        let h = q * inv_d;
        let dh_dq = ec * inv_d2;
        let dh_dec = -q * inv_d2;
        let dh_dslope = if need_slope_grad {
            h * (1.0 - h) * (q / ec).ln()
        } else {
            0.0
        };
        return (h, dh_dq, dh_dec, dh_dslope);
    }
    let log_ratio = (q / ec).ln();
    let h = 1.0 / (1.0 + (-slope * log_ratio).exp());
    let h_one_minus_h = h * (1.0 - h);
    let dh_dq = h_one_minus_h * slope / q;
    let dh_dec = -h_one_minus_h * slope / ec;
    let dh_dslope = if need_slope_grad {
        h_one_minus_h * log_ratio
    } else {
        0.0
    };
    (h, dh_dq, dh_dec, dh_dslope)
}

/// ゼロアロケーション版の 1 地域・1 チャネル変換（`adstock_weights_and_grad_into` 済みの重みを使用）。
#[allow(clippy::too_many_arguments)]
pub fn transform_media_1d_into(
    x: &[f64],
    n_times: usize,
    w: &[f64],
    dw: &[f64],
    ec: f64,
    slope: f64,
    max_lag: usize,
    hill_before_adstock: bool,
    need_slope_grad: bool,
    out_val: &mut [f64],
    out_da: &mut [f64],
    out_dec: &mut [f64],
    out_dsl: &mut [f64],
    scratch_h: &mut [f64],
    scratch_dec: &mut [f64],
    scratch_dsl: &mut [f64],
) {
    let tm = x.len();
    let lag_offset = tm - n_times;
    let t_full = max_lag.saturating_sub(lag_offset).min(n_times);

    if !hill_before_adstock {
        for t in 0..t_full {
            let src_t = lag_offset + t;
            let max_s = max_lag.min(src_t);
            let mut acc = 0.0;
            let mut dacc = 0.0;
            for s in 0..=max_s {
                let xv = x[src_t - s];
                acc += w[s] * xv;
                dacc += dw[s] * xv;
            }
            let (h, dh_dq, dh_dec, dh_dslope) =
                hill_and_grads_fast(acc, ec, slope, need_slope_grad);
            out_val[t] = h;
            out_da[t] = dh_dq * dacc;
            out_dec[t] = dh_dec;
            if need_slope_grad {
                out_dsl[t] = dh_dslope;
            }
        }

        let mut t = t_full;
        while t + 4 <= n_times {
            let src0 = lag_offset + t;
            let mut acc = [0.0f64; 4];
            let mut dacc = [0.0f64; 4];
            for s in 0..=max_lag {
                let ws = w[s];
                let dws = dw[s];
                let xs = &x[src0 - s..src0 - s + 4];
                for k in 0..4 {
                    let xv = xs[k];
                    acc[k] += ws * xv;
                    dacc[k] += dws * xv;
                }
            }
            for k in 0..4 {
                let (h, dh_dq, dh_dec, dh_dslope) =
                    hill_and_grads_fast(acc[k], ec, slope, need_slope_grad);
                out_val[t + k] = h;
                out_da[t + k] = dh_dq * dacc[k];
                out_dec[t + k] = dh_dec;
                if need_slope_grad {
                    out_dsl[t + k] = dh_dslope;
                }
            }
            t += 4;
        }

        while t < n_times {
            let src_t = lag_offset + t;
            let mut acc = 0.0;
            let mut dacc = 0.0;
            for s in 0..=max_lag {
                let xv = x[src_t - s];
                acc += w[s] * xv;
                dacc += dw[s] * xv;
            }
            let (h, dh_dq, dh_dec, dh_dslope) =
                hill_and_grads_fast(acc, ec, slope, need_slope_grad);
            out_val[t] = h;
            out_da[t] = dh_dq * dacc;
            out_dec[t] = dh_dec;
            if need_slope_grad {
                out_dsl[t] = dh_dslope;
            }
            t += 1;
        }
    } else {
        for t in 0..tm {
            let (h, _dh_dq, dh_dec, dh_dslope) =
                hill_and_grads_fast(x[t], ec, slope, need_slope_grad);
            scratch_h[t] = h;
            scratch_dec[t] = dh_dec;
            if need_slope_grad {
                scratch_dsl[t] = dh_dslope;
            }
        }
        adstock_series_and_grads_into(
            scratch_h,
            scratch_dec,
            scratch_dsl,
            n_times,
            lag_offset,
            t_full,
            w,
            dw,
            max_lag,
            need_slope_grad,
            out_val,
            out_da,
            out_dec,
            out_dsl,
        );
    }
}

/// 既にヒル変換（または `reach * Hill(freq)`）済みの時系列 `v, dv_dec, dv_dsl`（長さ `T_m`）に対して
/// アドストック畳み込みと `alpha` 微分を 4-wide 時間ブロックで適用する内部ヘルパ。
#[allow(clippy::too_many_arguments)]
fn adstock_series_and_grads_into(
    v: &[f64],
    dv_dec: &[f64],
    dv_dsl: &[f64],
    n_times: usize,
    lag_offset: usize,
    t_full: usize,
    w: &[f64],
    dw: &[f64],
    max_lag: usize,
    need_slope_grad: bool,
    out_val: &mut [f64],
    out_da: &mut [f64],
    out_dec: &mut [f64],
    out_dsl: &mut [f64],
) {
    for t in 0..t_full {
        let src_t = lag_offset + t;
        let max_s = max_lag.min(src_t);
        let mut acc_v = 0.0;
        let mut acc_a = 0.0;
        let mut acc_ec = 0.0;
        let mut acc_sl = 0.0;
        for s in 0..=max_s {
            let idx = src_t - s;
            let ws = w[s];
            let hv = v[idx];
            acc_v += ws * hv;
            acc_a += dw[s] * hv;
            acc_ec += ws * dv_dec[idx];
            if need_slope_grad {
                acc_sl += ws * dv_dsl[idx];
            }
        }
        out_val[t] = acc_v;
        out_da[t] = acc_a;
        out_dec[t] = acc_ec;
        if need_slope_grad {
            out_dsl[t] = acc_sl;
        }
    }

    let mut t = t_full;
    while t + 4 <= n_times {
        let src0 = lag_offset + t;
        let mut acc_v = [0.0f64; 4];
        let mut acc_a = [0.0f64; 4];
        let mut acc_ec = [0.0f64; 4];
        let mut acc_sl = [0.0f64; 4];
        for s in 0..=max_lag {
            let ws = w[s];
            let dws = dw[s];
            let base = src0 - s;
            let vs = &v[base..base + 4];
            let ecs = &dv_dec[base..base + 4];
            for k in 0..4 {
                let hv = vs[k];
                acc_v[k] += ws * hv;
                acc_a[k] += dws * hv;
                acc_ec[k] += ws * ecs[k];
            }
            if need_slope_grad {
                let sls = &dv_dsl[base..base + 4];
                for k in 0..4 {
                    acc_sl[k] += ws * sls[k];
                }
            }
        }
        out_val[t..t + 4].copy_from_slice(&acc_v);
        out_da[t..t + 4].copy_from_slice(&acc_a);
        out_dec[t..t + 4].copy_from_slice(&acc_ec);
        if need_slope_grad {
            out_dsl[t..t + 4].copy_from_slice(&acc_sl);
        }
        t += 4;
    }

    while t < n_times {
        let src_t = lag_offset + t;
        let mut acc_v = 0.0;
        let mut acc_a = 0.0;
        let mut acc_ec = 0.0;
        let mut acc_sl = 0.0;
        for s in 0..=max_lag {
            let idx = src_t - s;
            let ws = w[s];
            let hv = v[idx];
            acc_v += ws * hv;
            acc_a += dw[s] * hv;
            acc_ec += ws * dv_dec[idx];
            if need_slope_grad {
                acc_sl += ws * dv_dsl[idx];
            }
        }
        out_val[t] = acc_v;
        out_da[t] = acc_a;
        out_dec[t] = acc_ec;
        if need_slope_grad {
            out_dsl[t] = acc_sl;
        }
        t += 1;
    }
}

/// ゼロアロケーション版の 1 地域・1 R&F チャネル変換（`adstock_weights_and_grad_into` 済みの重みを使用）。
///
/// `Adstock(reach * Hill(freq; ec, slope); alpha)` の値および `(alpha, ec, slope)` 微分を
/// 呼び出し側の既存バッファへ書き込む。
#[allow(clippy::too_many_arguments)]
pub fn transform_rf_1d_into(
    reach: &[f64],
    freq: &[f64],
    n_times: usize,
    w: &[f64],
    dw: &[f64],
    ec: f64,
    slope: f64,
    max_lag: usize,
    need_slope_grad: bool,
    out_val: &mut [f64],
    out_da: &mut [f64],
    out_dec: &mut [f64],
    out_dsl: &mut [f64],
    scratch_v: &mut [f64],
    scratch_dec: &mut [f64],
    scratch_dsl: &mut [f64],
) {
    let tm = reach.len();
    debug_assert_eq!(tm, freq.len());
    debug_assert!(tm >= n_times);
    let lag_offset = tm - n_times;
    let t_full = max_lag.saturating_sub(lag_offset).min(n_times);

    for t in 0..tm {
        let r = reach[t];
        let f = freq[t];
        if r <= 0.0 || f <= 0.0 {
            scratch_v[t] = 0.0;
            scratch_dec[t] = 0.0;
            if need_slope_grad {
                scratch_dsl[t] = 0.0;
            }
            continue;
        }
        let (h, _dh_dq, dh_dec, dh_dslope) = hill_and_grads_fast(f, ec, slope, need_slope_grad);
        scratch_v[t] = r * h;
        scratch_dec[t] = r * dh_dec;
        if need_slope_grad {
            scratch_dsl[t] = r * dh_dslope;
        }
    }

    adstock_series_and_grads_into(
        scratch_v,
        scratch_dec,
        scratch_dsl,
        n_times,
        lag_offset,
        t_full,
        w,
        dw,
        max_lag,
        need_slope_grad,
        out_val,
        out_da,
        out_dec,
        out_dsl,
    );
}

/// ヒル飽和関数 `Hill(q; ec, slope) = 1 / (1 + (q / ec)^(-slope))` の値と
/// `(d/dq, d/dec, d/dslope)` を計算する。
///
/// `q <= 0.0` のときは値・全偏微分ともに `0.0` を返す。
#[inline]
pub fn hill_and_grads(q: f64, ec: f64, slope: f64) -> (f64, f64, f64, f64) {
    if q <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    // 数値安定性のため u = (q / ec)^(-slope) = exp(-slope * ln(q / ec)) として評価
    let log_ratio = (q / ec).ln();
    let neg_s_log = -slope * log_ratio;
    let h = 1.0 / (1.0 + neg_s_log.exp());
    let h_one_minus_h = h * (1.0 - h);

    // dh/dq     = h(1-h) * slope / q
    // dh/dec    = -h(1-h) * slope / ec
    // dh/dslope = h(1-h) * ln(q / ec)
    let dh_dq = h_one_minus_h * slope / q;
    let dh_dec = -h_one_minus_h * slope / ec;
    let dh_dslope = h_one_minus_h * log_ratio;

    (h, dh_dq, dh_dec, dh_dslope)
}

/// 1 地域・1 チャネルの時系列 `x`（長さ `T_m`）に対してアドストックとヒル関数を適用し、
/// 出力 `h`（長さ `T`）と各パラメータ `(alpha, ec, slope)` に関する偏微分ベクトルを返す。
pub struct MediaTransformOutput {
    pub values: Vec<f64>,
    pub d_alpha: Vec<f64>,
    pub d_ec: Vec<f64>,
    pub d_slope: Vec<f64>,
}

/// `hill_before_adstock` の設定に従って 1 地域・1 チャネルの変換と解析微分を計算する。
pub fn transform_media_1d(
    x: &[f64],
    n_times: usize,
    alpha: f64,
    ec: f64,
    slope: f64,
    max_lag: usize,
    decay_type: AdstockDecayType,
    hill_before_adstock: bool,
) -> MediaTransformOutput {
    let tm = x.len();
    debug_assert!(tm >= n_times);

    if !hill_before_adstock {
        // 既定: Adstock の後に Hill を適用
        let (adstocked, dad_dalpha) = apply_adstock_1d(x, n_times, alpha, max_lag, decay_type);
        let mut values = vec![0.0; n_times];
        let mut d_alpha = vec![0.0; n_times];
        let mut d_ec = vec![0.0; n_times];
        let mut d_slope = vec![0.0; n_times];

        for t in 0..n_times {
            let (h, dh_dq, dh_dec, dh_dslope) = hill_and_grads(adstocked[t], ec, slope);
            values[t] = h;
            d_alpha[t] = dh_dq * dad_dalpha[t];
            d_ec[t] = dh_dec;
            d_slope[t] = dh_dslope;
        }
        MediaTransformOutput {
            values,
            d_alpha,
            d_ec,
            d_slope,
        }
    } else {
        // Hill を先に全 T_m 期間へ適用してから Adstock を適用
        let mut hill_x = vec![0.0; tm];
        let mut dh_dec_x = vec![0.0; tm];
        let mut dh_dslope_x = vec![0.0; tm];
        for t in 0..tm {
            let (h, _dh_dq, dh_dec, dh_dslope) = hill_and_grads(x[t], ec, slope);
            hill_x[t] = h;
            dh_dec_x[t] = dh_dec;
            dh_dslope_x[t] = dh_dslope;
        }

        let lag_offset = tm - n_times;
        let (w, dw) = adstock_weights_and_grad(alpha, max_lag, decay_type);

        let mut values = vec![0.0; n_times];
        let mut d_alpha = vec![0.0; n_times];
        let mut d_ec = vec![0.0; n_times];
        let mut d_slope = vec![0.0; n_times];

        for t in 0..n_times {
            let src_t = lag_offset + t;
            let max_s = max_lag.min(src_t);
            let mut acc_v = 0.0;
            let mut acc_a = 0.0;
            let mut acc_ec = 0.0;
            let mut acc_sl = 0.0;
            for s in 0..=max_s {
                let idx = src_t - s;
                acc_v += w[s] * hill_x[idx];
                acc_a += dw[s] * hill_x[idx];
                acc_ec += w[s] * dh_dec_x[idx];
                acc_sl += w[s] * dh_dslope_x[idx];
            }
            values[t] = acc_v;
            d_alpha[t] = acc_a;
            d_ec[t] = acc_ec;
            d_slope[t] = acc_sl;
        }

        MediaTransformOutput {
            values,
            d_alpha,
            d_ec,
            d_slope,
        }
    }
}

/// 到達人数（Reach: `reach`, 長さ `T_m`）と接触頻度（Frequency: `freq`, 長さ `T_m`）に対して、
/// Meridian の R&F 変換 `Adstock(reach * Hill(freq; ec, slope); alpha)` と
/// 各パラメータ `(alpha, ec, slope)` に関する解析微分を計算する。
pub fn transform_rf_1d(
    reach: &[f64],
    freq: &[f64],
    n_times: usize,
    alpha: f64,
    ec: f64,
    slope: f64,
    max_lag: usize,
    decay_type: AdstockDecayType,
) -> MediaTransformOutput {
    let tm = reach.len();
    debug_assert_eq!(tm, freq.len());
    debug_assert!(tm >= n_times);

    let mut rf_val = vec![0.0; tm];
    let mut drf_dec = vec![0.0; tm];
    let mut drf_dslope = vec![0.0; tm];
    for t in 0..tm {
        let r = reach[t];
        if r <= 0.0 || freq[t] <= 0.0 {
            continue;
        }
        let (h, _dh_dq, dh_dec, dh_dslope) = hill_and_grads(freq[t], ec, slope);
        rf_val[t] = r * h;
        drf_dec[t] = r * dh_dec;
        drf_dslope[t] = r * dh_dslope;
    }

    let lag_offset = tm - n_times;
    let (w, dw) = adstock_weights_and_grad(alpha, max_lag, decay_type);

    let mut values = vec![0.0; n_times];
    let mut d_alpha = vec![0.0; n_times];
    let mut d_ec = vec![0.0; n_times];
    let mut d_slope = vec![0.0; n_times];

    for t in 0..n_times {
        let src_t = lag_offset + t;
        let max_s = max_lag.min(src_t);
        let mut acc_v = 0.0;
        let mut acc_a = 0.0;
        let mut acc_ec = 0.0;
        let mut acc_sl = 0.0;
        for s in 0..=max_s {
            let idx = src_t - s;
            acc_v += w[s] * rf_val[idx];
            acc_a += dw[s] * rf_val[idx];
            acc_ec += w[s] * drf_dec[idx];
            acc_sl += w[s] * drf_dslope[idx];
        }
        values[t] = acc_v;
        d_alpha[t] = acc_a;
        d_ec[t] = acc_ec;
        d_slope[t] = acc_sl;
    }

    MediaTransformOutput {
        values,
        d_alpha,
        d_ec,
        d_slope,
    }
}
