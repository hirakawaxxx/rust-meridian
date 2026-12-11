//! Google Meridian の既定事前分布（`PriorDistribution`）と確率分布仕様。

use serde::{Deserialize, Serialize};

/// 事前分布として指定可能な確率分布。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Distribution {
    /// 正規分布 `Normal(loc, scale)`（制約空間: R）。
    Normal { loc: f64, scale: f64 },
    /// 半正規分布 `HalfNormal(scale)`（制約空間: (0, +inf)）。
    HalfNormal { scale: f64 },
    /// 対数正規分布 `LogNormal(loc, scale)`（制約空間: (0, +inf)）。
    LogNormal { loc: f64, scale: f64 },
    /// 一様分布 `Uniform(low, high)`（制約空間: (low, high)）。
    Uniform { low: f64, high: f64 },
    /// 切断正規分布 `TruncatedNormal(loc, scale, low, high)`（制約空間: (low, high)）。
    TruncatedNormal {
        loc: f64,
        scale: f64,
        low: f64,
        high: f64,
    },
    /// ベータ分布 `Beta(concentration1, concentration0)`（制約空間: (0, 1)）。
    Beta {
        concentration1: f64,
        concentration0: f64,
    },
    /// ガンマ分布 `Gamma(concentration, rate)`（制約空間: (0, +inf)）。
    Gamma { concentration: f64, rate: f64 },
    /// 固定値 `Deterministic(value)`（サンプリング対象外）。
    Deterministic { value: f64 },
}

/// 単一分布（全チャネル共通）またはチャネル別分布配列を保持するラッパー。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PriorParam {
    /// 全要素に同一の事前分布を適用する。
    Scalar(Distribution),
    /// 要素（チャネル等）ごとに異なる事前分布を適用する。
    PerElement(Vec<Distribution>),
}

impl From<Distribution> for PriorParam {
    fn from(dist: Distribution) -> Self {
        Self::Scalar(dist)
    }
}

impl PriorParam {
    /// インデックス `idx` に対応する事前分布を返す（配列が短い場合は末尾または先頭へフォールバックせず、範囲内を返す）。
    #[inline]
    pub fn at(&self, idx: usize) -> Distribution {
        match self {
            Self::Scalar(d) => *d,
            Self::PerElement(v) => v[idx.min(v.len().saturating_sub(1))],
        }
    }

    /// すべての要素が `Deterministic` かどうかを返す。
    pub fn is_all_deterministic(&self) -> bool {
        match self {
            Self::Scalar(d) => matches!(d, Distribution::Deterministic { .. }),
            Self::PerElement(v) => {
                !v.is_empty()
                    && v.iter()
                        .all(|d| matches!(d, Distribution::Deterministic { .. }))
            }
        }
    }
}

/// Meridian のパラメータ別事前分布定義。
///
/// `Default::default()` は公式 Meridian ドキュメントの既定事前分布に一致する。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorDistribution {
    /// 基準地域を除く地域切片 `tau_g_excl_baseline`（既定: `Normal(0, 5)`）。
    pub tau_g_excl_baseline: Distribution,
    /// 時間ノット値 `knot_values`（既定: `Normal(0, 5)`）。
    pub knot_values: Distribution,
    /// 統制変数の係数（階層平均）`gamma_c`（既定: `Normal(0, 5)`）。
    pub gamma_c: Distribution,
    /// 統制変数の地域間標準偏差 `xi_c`（既定: `HalfNormal(5)`）。
    #[serde(default = "default_half_normal_5")]
    pub xi_c: Distribution,
    /// 残差標準偏差 `sigma`（既定: `HalfNormal(5)`）。
    pub sigma: Distribution,
    /// 有料メディア ROI `roi_m`（既定: `LogNormal(0.2, 0.9)`、チャネル別指定可）。
    pub roi_m: PriorParam,
    /// 有料メディア直接係数 `beta_m`（`media_prior_type == Coefficient` 時に使用、既定: `HalfNormal(5)`）。
    #[serde(default = "default_beta_m")]
    pub beta_m: PriorParam,
    /// メディア効果の地域間標準偏差 `eta_m`（既定: `HalfNormal(1)`、チャネル別指定可）。
    pub eta_m: PriorParam,
    /// アドストック減衰率 `alpha_m`（既定: `Uniform(0, 1)`、チャネル別指定可）。
    pub alpha_m: PriorParam,
    /// ヒル関数の半飽和点 `ec_m`（既定: `TruncatedNormal(0.8, 0.8, 0.1, 10.0)`、チャネル別指定可）。
    pub ec_m: PriorParam,
    /// ヒル関数の傾き `slope_m`（既定: `Deterministic(1.0)`、チャネル別指定可）。
    pub slope_m: PriorParam,
    /// 有料 R&F チャネル ROI `roi_rf`（既定: `LogNormal(0.2, 0.9)`）。
    pub roi_rf: PriorParam,
    /// 有料 R&F 直接係数 `beta_rf`（`rf_prior_type == Coefficient` 時に使用、既定: `HalfNormal(5)`）。
    #[serde(default = "default_beta_m")]
    pub beta_rf: PriorParam,
    /// R&F 効果の地域間標準偏差 `eta_rf`（既定: `HalfNormal(1)`）。
    pub eta_rf: PriorParam,
    /// R&F アドストック減衰率 `alpha_rf`（既定: `Uniform(0, 1)`）。
    pub alpha_rf: PriorParam,
    /// R&F 接触頻度ヒル半飽和点 `ec_rf`（既定: `HalfNormal(3)`）。
    pub ec_rf: PriorParam,
    /// R&F 接触頻度ヒル傾き `slope_rf`（既定: `LogNormal(0.7, 0.4)`）。
    pub slope_rf: PriorParam,
    /// オーガニック媒体係数 `beta_om`（既定: `HalfNormal(5)`）。
    pub beta_om: PriorParam,
    /// オーガニック媒体の地域間標準偏差 `eta_om`（既定: `HalfNormal(1)`）。
    pub eta_om: PriorParam,
    /// オーガニック媒体アドストック減衰率 `alpha_om`（既定: `Uniform(0, 1)`）。
    pub alpha_om: PriorParam,
    /// オーガニック媒体ヒル半飽和点 `ec_om`（既定: `TruncatedNormal(0.8, 0.8, 0.1, 10.0)`）。
    pub ec_om: PriorParam,
    /// オーガニック媒体ヒル傾き `slope_om`（既定: `Deterministic(1.0)`）。
    pub slope_om: PriorParam,
    /// 非メディア施策係数（階層平均）`gamma_n`（既定: `Normal(0, 5)`）。
    pub gamma_n: Distribution,
    /// 非メディア施策の地域間標準偏差 `xi_n`（既定: `HalfNormal(5)`）。
    #[serde(default = "default_half_normal_5")]
    pub xi_n: Distribution,
}

fn default_beta_m() -> PriorParam {
    PriorParam::Scalar(Distribution::HalfNormal { scale: 5.0 })
}

fn default_half_normal_5() -> Distribution {
    Distribution::HalfNormal { scale: 5.0 }
}

impl Default for PriorDistribution {
    fn default() -> Self {
        Self {
            tau_g_excl_baseline: Distribution::Normal {
                loc: 0.0,
                scale: 5.0,
            },
            knot_values: Distribution::Normal {
                loc: 0.0,
                scale: 5.0,
            },
            gamma_c: Distribution::Normal {
                loc: 0.0,
                scale: 5.0,
            },
            xi_c: Distribution::HalfNormal { scale: 5.0 },
            sigma: Distribution::HalfNormal { scale: 5.0 },
            roi_m: Distribution::LogNormal {
                loc: 0.2,
                scale: 0.9,
            }
            .into(),
            beta_m: Distribution::HalfNormal { scale: 5.0 }.into(),
            eta_m: Distribution::HalfNormal { scale: 1.0 }.into(),
            alpha_m: Distribution::Uniform {
                low: 0.0,
                high: 1.0,
            }
            .into(),
            ec_m: Distribution::TruncatedNormal {
                loc: 0.8,
                scale: 0.8,
                low: 0.1,
                high: 10.0,
            }
            .into(),
            slope_m: Distribution::Deterministic { value: 1.0 }.into(),
            roi_rf: Distribution::LogNormal {
                loc: 0.2,
                scale: 0.9,
            }
            .into(),
            beta_rf: Distribution::HalfNormal { scale: 5.0 }.into(),
            eta_rf: Distribution::HalfNormal { scale: 1.0 }.into(),
            alpha_rf: Distribution::Uniform {
                low: 0.0,
                high: 1.0,
            }
            .into(),
            ec_rf: Distribution::HalfNormal { scale: 3.0 }.into(),
            slope_rf: Distribution::LogNormal {
                loc: 0.7,
                scale: 0.4,
            }
            .into(),
            beta_om: Distribution::HalfNormal { scale: 5.0 }.into(),
            eta_om: Distribution::HalfNormal { scale: 1.0 }.into(),
            alpha_om: Distribution::Uniform {
                low: 0.0,
                high: 1.0,
            }
            .into(),
            ec_om: Distribution::TruncatedNormal {
                loc: 0.8,
                scale: 0.8,
                low: 0.1,
                high: 10.0,
            }
            .into(),
            slope_om: Distribution::Deterministic { value: 1.0 }.into(),
            gamma_n: Distribution::Normal {
                loc: 0.0,
                scale: 5.0,
            },
            xi_n: Distribution::HalfNormal { scale: 5.0 },
        }
    }
}
