//! 時間変動切片 `mu_t` のノット（節点）配置と線形補間重み行列。

use serde::{Deserialize, Serialize};

/// 時間ノット補間行列 `W`（形状 `(T, K)`）。
///
/// 各時点 `t` の時間切片は `mu_t = sum_k W[t, k] * b_k` で計算される。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnotBasis {
    /// 期間数 `T`。
    pub n_times: usize,
    /// ノットの配置時点インデックス（昇順、範囲 `0..T`、長さ `K`）。
    pub knot_positions: Vec<f64>,
    /// 行優先の補間重み行列（サイズ `T * K`）。
    weights: Vec<f64>,
}

impl KnotBasis {
    /// Meridian の既定ルールに従ってノットを配置する。
    ///
    /// - 単一地域モデル（`n_geos == 1`）: `K = 1`（時間固定の定数切片）
    /// - 複数地域モデル（`n_geos > 1`）: `K = n_times`（全時点にノット配置）
    pub fn default_for(n_geos: usize, n_times: usize) -> Self {
        if n_geos <= 1 {
            Self::from_n_knots(n_times, 1)
        } else {
            Self::from_n_knots(n_times, n_times)
        }
    }

    /// 指定されたノット数 `n_knots`（`1 <= K <= T`）を `0..=(T-1)` に等間隔配置する。
    pub fn from_n_knots(n_times: usize, n_knots: usize) -> Self {
        assert!(n_times >= 1, "n_times は 1 以上必要です");
        let k = n_knots.clamp(1, n_times);
        let positions: Vec<f64> = if k == 1 {
            vec![0.0]
        } else {
            let step = ((n_times - 1) as f64) / ((k - 1) as f64);
            (0..k).map(|i| (i as f64) * step).collect()
        };
        Self::from_positions(n_times, positions)
    }

    /// 任意の昇順ノット位置（範囲 `0..=T-1`）から線形補間重み行列を構築する。
    pub fn from_positions(n_times: usize, knot_positions: Vec<f64>) -> Self {
        assert!(n_times >= 1, "n_times は 1 以上必要です");
        assert!(
            !knot_positions.is_empty(),
            "knot_positions は 1 件以上必要です"
        );
        for pair in knot_positions.windows(2) {
            assert!(
                pair[0] < pair[1],
                "knot_positions は狭義単調増加である必要があります"
            );
        }

        let k = knot_positions.len();
        let mut weights = vec![0.0; n_times * k];

        if k == 1 {
            for t in 0..n_times {
                weights[t] = 1.0;
            }
        } else {
            for t in 0..n_times {
                let tf = t as f64;
                if tf <= knot_positions[0] {
                    weights[t * k] = 1.0;
                } else if tf >= knot_positions[k - 1] {
                    weights[t * k + (k - 1)] = 1.0;
                } else {
                    // knot_positions[lo] <= tf <= knot_positions[lo + 1] となる区間を探す
                    let mut lo = 0;
                    while lo + 1 < k && knot_positions[lo + 1] < tf {
                        lo += 1;
                    }
                    let hi = lo + 1;
                    let dist = knot_positions[hi] - knot_positions[lo];
                    let w_hi = (tf - knot_positions[lo]) / dist;
                    let w_lo = 1.0 - w_hi;
                    weights[t * k + lo] = w_lo;
                    weights[t * k + hi] = w_hi;
                }
            }
        }

        Self {
            n_times,
            knot_positions,
            weights,
        }
    }

    /// ノット数 `K`。
    #[inline]
    pub fn n_knots(&self) -> usize {
        self.knot_positions.len()
    }

    /// 時点 `t`、ノット `k` の線形補間重み `W[t, k]`。
    #[inline]
    pub fn weight(&self, t: usize, k: usize) -> f64 {
        self.weights[t * self.knot_positions.len() + k]
    }

    /// ノット値 `b`（長さ `K`）から時間切片 `mu`（長さ `T`）を計算する。
    pub fn interpolate(&self, knot_values: &[f64]) -> Vec<f64> {
        let k = self.n_knots();
        debug_assert_eq!(knot_values.len(), k);
        let mut mu = vec![0.0; self.n_times];
        for t in 0..self.n_times {
            let row = &self.weights[t * k..(t + 1) * k];
            let mut sum = 0.0;
            for j in 0..k {
                sum += row[j] * knot_values[j];
            }
            mu[t] = sum;
        }
        mu
    }

    /// 逆伝播: `dL/dmu`（長さ `T`）から `dL/db`（長さ `K`）を `grad_b` に加算する。
    pub fn backprop_add(&self, grad_mu: &[f64], grad_b: &mut [f64]) {
        let k = self.n_knots();
        debug_assert_eq!(grad_mu.len(), self.n_times);
        debug_assert_eq!(grad_b.len(), k);
        for t in 0..self.n_times {
            let g_t = grad_mu[t];
            if g_t == 0.0 {
                continue;
            }
            let row = &self.weights[t * k..(t + 1) * k];
            for j in 0..k {
                grad_b[j] += row[j] * g_t;
            }
        }
    }
}
