//! 時間変動切片 `mu_t` のノット（節点）配置と線形補間重み行列。

use serde::{Deserialize, Serialize};

use crate::ModelSpec;

/// 各時点の疎な線形補間エントリ（非ゼロ重みは最大 2 個）。
#[derive(Debug, Clone, Copy, PartialEq)]
struct KnotRow {
    lo: usize,
    hi: usize,
    w_lo: f64,
    w_hi: f64,
}

/// 時間ノット補間行列 `W`（形状 `(T, K)`、各行最大 2 要素の疎表現）。
///
/// 各時点 `t` の時間切片は `mu_t = sum_k W[t, k] * b_k` で計算される。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "KnotBasisWeights", into = "KnotBasisWeights")]
pub struct KnotBasis {
    /// 期間数 `T`。
    pub n_times: usize,
    /// ノットの配置時点インデックス（昇順、範囲 `0..T`、長さ `K`）。
    pub knot_positions: Vec<f64>,
    /// 各時点 `t` の左右ノット添字と重み（長さ `T`）。
    rows: Vec<KnotRow>,
}

// 保存形式は従来の密行列を使い、計算時だけ疎な表現を保持する。
#[derive(Serialize, Deserialize)]
#[serde(rename = "KnotBasis")]
struct KnotBasisWeights {
    n_times: usize,
    knot_positions: Vec<f64>,
    weights: Vec<f64>,
}

impl From<KnotBasis> for KnotBasisWeights {
    fn from(basis: KnotBasis) -> Self {
        let k = basis.n_knots();
        let mut weights = vec![0.0; basis.n_times * k];
        for (row, r) in weights.chunks_exact_mut(k).zip(&basis.rows) {
            row[r.lo] = r.w_lo;
            if r.hi != r.lo {
                row[r.hi] = r.w_hi;
            }
        }
        Self {
            n_times: basis.n_times,
            knot_positions: basis.knot_positions,
            weights,
        }
    }
}

impl TryFrom<KnotBasisWeights> for KnotBasis {
    type Error = &'static str;

    fn try_from(saved: KnotBasisWeights) -> Result<Self, Self::Error> {
        let k = saved.knot_positions.len();
        if saved.n_times == 0
            || k == 0
            || !saved
                .knot_positions
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            || saved.n_times.checked_mul(k) != Some(saved.weights.len())
        {
            return Err("invalid knot basis dimensions or positions");
        }
        let mut basis = Self::from_positions(saved.n_times, saved.knot_positions);
        for (r, row) in basis.rows.iter_mut().zip(saved.weights.chunks_exact(k)) {
            if row
                .iter()
                .enumerate()
                .any(|(index, &weight)| index != r.lo && index != r.hi && weight != 0.0)
            {
                return Err("unexpected nonzero knot weight");
            }
            r.w_lo = row[r.lo];
            if r.hi != r.lo {
                r.w_hi = row[r.hi];
            }
        }
        Ok(basis)
    }
}

#[cfg(test)]
#[test]
fn knot_basis_keeps_dense_json_format() {
    let saved = serde_json::json!({
        "n_times": 3,
        "knot_positions": [0.0, 2.0],
        "weights": [1.0, 0.0, 0.5, 0.5, 0.0, 1.0],
    });
    let basis: KnotBasis = serde_json::from_value(saved.clone()).unwrap();
    assert_eq!(basis.interpolate(&[2.0, 6.0]), vec![2.0, 4.0, 6.0]);
    assert_eq!(serde_json::to_value(basis).unwrap(), saved);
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

    /// `ModelSpec` のノット指定（`knot_positions` > `n_knots` > Meridian 既定）から構築する。
    pub fn for_spec(spec: &ModelSpec, n_geos: usize, n_times: usize) -> Self {
        match (&spec.knot_positions, spec.n_knots) {
            (Some(pos), _) => {
                Self::from_positions(n_times, pos.iter().map(|&p| p as f64).collect())
            }
            (None, Some(k)) => Self::from_n_knots(n_times, k),
            (None, None) => Self::default_for(n_geos, n_times),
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
        let mut rows = Vec::with_capacity(n_times);

        if k == 1 {
            for _ in 0..n_times {
                rows.push(KnotRow {
                    lo: 0,
                    hi: 0,
                    w_lo: 1.0,
                    w_hi: 0.0,
                });
            }
        } else {
            for t in 0..n_times {
                let tf = t as f64;
                if tf <= knot_positions[0] {
                    rows.push(KnotRow {
                        lo: 0,
                        hi: 0,
                        w_lo: 1.0,
                        w_hi: 0.0,
                    });
                } else if tf >= knot_positions[k - 1] {
                    rows.push(KnotRow {
                        lo: k - 1,
                        hi: k - 1,
                        w_lo: 1.0,
                        w_hi: 0.0,
                    });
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
                    rows.push(KnotRow { lo, hi, w_lo, w_hi });
                }
            }
        }

        Self {
            n_times,
            knot_positions,
            rows,
        }
    }

    /// ノット数 `K`。
    #[inline]
    pub fn n_knots(&self) -> usize {
        self.knot_positions.len()
    }

    /// ノット値 `b`（長さ `K`）から時間切片 `mu`（長さ `T`）を既存バッファへ書き込む（ゼロアロケーション）。
    #[inline]
    pub fn interpolate_into(&self, knot_values: &[f64], out: &mut [f64]) {
        debug_assert_eq!(knot_values.len(), self.n_knots());
        debug_assert!(out.len() >= self.n_times);
        for (t, r) in self.rows.iter().enumerate() {
            out[t] = if r.lo == r.hi {
                r.w_lo * knot_values[r.lo]
            } else {
                r.w_lo * knot_values[r.lo] + r.w_hi * knot_values[r.hi]
            };
        }
    }

    /// ノット値 `b`（長さ `K`）から時間切片 `mu`（長さ `T`）を計算する。
    pub fn interpolate(&self, knot_values: &[f64]) -> Vec<f64> {
        let mut mu = vec![0.0; self.n_times];
        self.interpolate_into(knot_values, &mut mu);
        mu
    }

    /// 逆伝播: `dL/dmu`（長さ `T`）から `dL/db`（長さ `K`）を `grad_b` に加算する。
    #[inline]
    pub fn backprop_add(&self, grad_mu: &[f64], grad_b: &mut [f64]) {
        debug_assert_eq!(grad_mu.len(), self.n_times);
        debug_assert_eq!(grad_b.len(), self.n_knots());
        for (t, r) in self.rows.iter().enumerate() {
            let g_t = grad_mu[t];
            if g_t == 0.0 {
                continue;
            }
            grad_b[r.lo] += r.w_lo * g_t;
            if r.lo != r.hi {
                grad_b[r.hi] += r.w_hi * g_t;
            }
        }
    }
}
