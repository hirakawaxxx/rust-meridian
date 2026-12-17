//! 行優先（row-major）の連続メモリで 2 次元・3 次元配列を表現する軽量コンテナ。

use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::DataError;

/// 形状 `(d0, d1)` の 2 次元浮動小数点配列。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Array2D {
    shape: [usize; 2],
    data: Vec<f64>,
}

impl Array2D {
    /// 形状と要素ベクタから 2 次元配列を構築する。
    pub fn from_vec(d0: usize, d1: usize, data: Vec<f64>) -> Result<Self, DataError> {
        let expected = d0.checked_mul(d1).ok_or_else(|| {
            DataError::InvalidDimensions(format!(
                "2D 配列のサイズがオーバーフローしました: ({d0}, {d1})"
            ))
        })?;
        if data.len() != expected {
            return Err(DataError::InvalidDimensions(format!(
                "Array2D 要素数不一致: shape=({d0}, {d1}) に対し len={}",
                data.len()
            )));
        }
        Ok(Self {
            shape: [d0, d1],
            data,
        })
    }

    /// ゼロ初期化した 2 次元配列を生成する。
    pub fn zeros(d0: usize, d1: usize) -> Self {
        Self {
            shape: [d0, d1],
            data: vec![0.0; d0 * d1],
        }
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.shape[0], self.shape[1])
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// 要素ベクタを取り出す。
    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        debug_assert!(i < self.shape[0] && j < self.shape[1]);
        self.data[i * self.shape[1] + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        debug_assert!(i < self.shape[0] && j < self.shape[1]);
        self.data[i * self.shape[1] + j] = value;
    }

    /// すべての要素が有限値（NaN / Inf でない）か確認する。
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }
}

/// 形状 `(d0, d1, d2)` の 3 次元浮動小数点配列。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Array3D {
    shape: [usize; 3],
    data: Vec<f64>,
}

impl Array3D {
    /// 形状と要素ベクタから 3 次元配列を構築する。
    pub fn from_vec(d0: usize, d1: usize, d2: usize, data: Vec<f64>) -> Result<Self, DataError> {
        let expected = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or_else(|| {
                DataError::InvalidDimensions(format!(
                    "3D 配列のサイズがオーバーフローしました: ({d0}, {d1}, {d2})"
                ))
            })?;
        if data.len() != expected {
            return Err(DataError::InvalidDimensions(format!(
                "Array3D 要素数不一致: shape=({d0}, {d1}, {d2}) に対し len={}",
                data.len()
            )));
        }
        Ok(Self {
            shape: [d0, d1, d2],
            data,
        })
    }

    /// ゼロ初期化した 3 次元配列を生成する。
    pub fn zeros(d0: usize, d1: usize, d2: usize) -> Self {
        Self {
            shape: [d0, d1, d2],
            data: vec![0.0; d0 * d1 * d2],
        }
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.shape[0], self.shape[1], self.shape[2])
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// 要素ベクタを取り出す。
    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize, k: usize) -> f64 {
        debug_assert!(i < self.shape[0] && j < self.shape[1] && k < self.shape[2]);
        let idx = (i * self.shape[1] + j) * self.shape[2] + k;
        self.data[idx]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, k: usize, value: f64) {
        debug_assert!(i < self.shape[0] && j < self.shape[1] && k < self.shape[2]);
        let idx = (i * self.shape[1] + j) * self.shape[2] + k;
        self.data[idx] = value;
    }

    /// 第 3 軸を `k` に固定した `[d0][d1]` の系列を取り出す。
    pub fn series(&self, k: usize) -> Vec<Vec<f64>> {
        (0..self.shape[0])
            .map(|i| (0..self.shape[1]).map(|j| self.get(i, j, k)).collect())
            .collect()
    }

    /// 第 3 軸を `k` に固定し、全 `i` と `j ∈ js` の要素を `i` 外側の順で合計する。
    pub fn sum_k(&self, k: usize, js: Range<usize>) -> f64 {
        let mut sum = 0.0;
        for i in 0..self.shape[0] {
            for j in js.clone() {
                sum += self.get(i, j, k);
            }
        }
        sum
    }

    /// すべての要素が有限値（NaN / Inf でない）か確認する。
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }
}
