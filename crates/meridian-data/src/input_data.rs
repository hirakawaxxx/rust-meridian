//! Meridian の地域 × 時間パネル入力データ（`InputData`）と検証ロジック。

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{Array2D, Array3D, DataError};

/// Google Meridian の入力データ仕様に対応するパネルデータ構造。
///
/// - `G`: 地域数（`geos.len()`、全国単一モデルでは `1`）
/// - `T`: 成果指標の観測期間数（`times.len()`）
/// - `T_m`: メディア観測期間数（`media_times.len() >= T`、過去ラグ用の先行期間を含められる）
/// - `M`: 有料メディアチャネル数（`media_channels.len()`）
/// - `C`: 統制変数数（`control_variables.len()`）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputData {
    /// 地域ラベル（長さ `G`）。
    pub geos: Vec<String>,
    /// 成果指標の時点ラベル（長さ `T`、時系列昇順）。
    pub times: Vec<String>,
    /// メディアの時点ラベル（長さ `T_m >= T`、末尾 `T` 要素は `times` と一致）。
    pub media_times: Vec<String>,
    /// 有料メディアチャネル名（長さ `M`）。
    pub media_channels: Vec<String>,
    /// 統制変数名（長さ `C`）。
    pub control_variables: Vec<String>,
    /// 成果指標（KPI）、形状 `(G, T)`。
    pub kpi: Array2D,
    /// KPI 1 単位あたりの収益、形状 `(G, T)`。`None` の場合は KPI 自体を収益相当として扱う。
    pub revenue_per_kpi: Option<Array2D>,
    /// 地域人口、長さ `G`（すべて厳密に正）。
    pub population: Vec<f64>,
    /// 有料メディア投下量（インプレッション等）、形状 `(G, T_m, M)`（非負）。
    pub media: Array3D,
    /// 有料メディア広告費、形状 `(G, T, M)`（非負）。
    pub media_spend: Array3D,
    /// 統制変数、形状 `(G, T, C)`。`C == 0` の場合は `None`。
    pub controls: Option<Array3D>,
    /// 有料 R&F（到達人数・接触頻度）チャネル名（長さ `R`）。
    #[serde(default)]
    pub rf_channels: Vec<String>,
    /// 到達人数（Reach）、形状 `(G, T_m, R)`（非負）。`R == 0` の場合は `None`。
    #[serde(default)]
    pub reach: Option<Array3D>,
    /// 接触頻度（Frequency）、形状 `(G, T_m, R)`（非負）。`R == 0` の場合は `None`。
    #[serde(default)]
    pub frequency: Option<Array3D>,
    /// 有料 R&F チャネル広告費、形状 `(G, T, R)`（非負）。`R == 0` の場合は `None`。
    #[serde(default)]
    pub rf_spend: Option<Array3D>,
    /// オーガニック媒体チャネル名（長さ `O`）。
    #[serde(default)]
    pub organic_media_channels: Vec<String>,
    /// オーガニック媒体投下量、形状 `(G, T_m, O)`（非負）。`O == 0` の場合は `None`。
    #[serde(default)]
    pub organic_media: Option<Array3D>,
    /// 非メディア施策名（長さ `N`）。
    #[serde(default)]
    pub non_media_treatments: Vec<String>,
    /// 非メディア施策データ、形状 `(G, T, N)`。`N == 0` の場合は `None`。
    #[serde(default)]
    pub non_media_data: Option<Array3D>,
}

impl InputData {
    /// 地域数 `G`。
    pub fn n_geos(&self) -> usize {
        self.geos.len()
    }

    /// 成果指標の期間数 `T`。
    pub fn n_times(&self) -> usize {
        self.times.len()
    }

    /// メディアの期間数 `T_m`。
    pub fn n_media_times(&self) -> usize {
        self.media_times.len()
    }

    /// メディアチャネル数 `M`。
    pub fn n_media_channels(&self) -> usize {
        self.media_channels.len()
    }

    /// 統制変数数 `C`。
    pub fn n_controls(&self) -> usize {
        self.control_variables.len()
    }

    /// 有料 R&F チャネル数 `R`。
    pub fn n_rf_channels(&self) -> usize {
        self.rf_channels.len()
    }

    /// オーガニック媒体チャネル数 `O`。
    pub fn n_organic_media_channels(&self) -> usize {
        self.organic_media_channels.len()
    }

    /// 非メディア施策数 `N`。
    pub fn n_non_media_treatments(&self) -> usize {
        self.non_media_treatments.len()
    }

    /// 全国単一モデル（`G == 1`）かどうかを返す。
    pub fn is_national(&self) -> bool {
        self.geos.len() == 1
    }

    /// 入力データの整合性（次元・重複・有限値・符号制約）を検証する。
    pub fn validate(&self) -> Result<(), DataError> {
        let g = self.n_geos();
        let t = self.n_times();
        let tm = self.n_media_times();
        let m = self.n_media_channels();
        let c = self.n_controls();
        let r = self.n_rf_channels();
        let o = self.n_organic_media_channels();
        let n = self.n_non_media_treatments();

        if g == 0 {
            return Err(DataError::InvalidDimensions(
                "geos は 1 件以上必要です".into(),
            ));
        }
        if t == 0 {
            return Err(DataError::InvalidDimensions(
                "times は 1 件以上必要です".into(),
            ));
        }
        if tm < t {
            return Err(DataError::InvalidDimensions(format!(
                "media_times の長さ ({tm}) は times の長さ ({t}) 以上である必要があります"
            )));
        }

        ensure_unique(&self.geos, "geos")?;
        ensure_unique(&self.times, "times")?;
        ensure_unique(&self.media_times, "media_times")?;
        ensure_unique(&self.media_channels, "media_channels")?;
        ensure_unique(&self.control_variables, "control_variables")?;
        ensure_unique(&self.rf_channels, "rf_channels")?;
        ensure_unique(&self.organic_media_channels, "organic_media_channels")?;
        ensure_unique(&self.non_media_treatments, "non_media_treatments")?;

        // media_times の末尾 T 要素が times と一致することを確認
        let lag_offset = tm - t;
        if self.media_times[lag_offset..] != self.times[..] {
            return Err(DataError::ValidationError(
                "media_times の末尾 T 要素が times と一致していません".into(),
            ));
        }

        // kpi
        if self.kpi.shape() != (g, t) {
            return Err(DataError::InvalidDimensions(format!(
                "kpi の形状が不正です: expected=({g}, {t}), actual={:?}",
                self.kpi.shape()
            )));
        }
        if !self.kpi.all_finite() {
            return Err(DataError::NonFiniteValue("kpi".into()));
        }

        // revenue_per_kpi
        if let Some(ref rpk) = self.revenue_per_kpi {
            if rpk.shape() != (g, t) {
                return Err(DataError::InvalidDimensions(format!(
                    "revenue_per_kpi の形状が不正です: expected=({g}, {t}), actual={:?}",
                    rpk.shape()
                )));
            }
            if !rpk.all_finite() {
                return Err(DataError::NonFiniteValue("revenue_per_kpi".into()));
            }
            if rpk.as_slice().iter().any(|&v| v < 0.0) {
                return Err(DataError::ValidationError(
                    "revenue_per_kpi に負の値が含まれています".into(),
                ));
            }
        }

        // population
        if self.population.len() != g {
            return Err(DataError::InvalidDimensions(format!(
                "population の長さが不正です: expected={g}, actual={}",
                self.population.len()
            )));
        }
        for (idx, &pop) in self.population.iter().enumerate() {
            if !pop.is_finite() {
                return Err(DataError::NonFiniteValue(format!("population[{idx}]")));
            }
            if pop <= 0.0 {
                return Err(DataError::ValidationError(format!(
                    "population[{idx}] は正の値である必要があります: {pop}"
                )));
            }
        }

        // media & media_spend
        if self.media.shape() != (g, tm, m) {
            return Err(DataError::InvalidDimensions(format!(
                "media の形状が不正です: expected=({g}, {tm}, {m}), actual={:?}",
                self.media.shape()
            )));
        }
        if !self.media.all_finite() {
            return Err(DataError::NonFiniteValue("media".into()));
        }
        if self.media.as_slice().iter().any(|&v| v < 0.0) {
            return Err(DataError::ValidationError(
                "media に負の値が含まれています".into(),
            ));
        }

        if self.media_spend.shape() != (g, t, m) {
            return Err(DataError::InvalidDimensions(format!(
                "media_spend の形状が不正です: expected=({g}, {t}, {m}), actual={:?}",
                self.media_spend.shape()
            )));
        }
        if !self.media_spend.all_finite() {
            return Err(DataError::NonFiniteValue("media_spend".into()));
        }
        if self.media_spend.as_slice().iter().any(|&v| v < 0.0) {
            return Err(DataError::ValidationError(
                "media_spend に負の値が含まれています".into(),
            ));
        }

        // controls
        match (&self.controls, c) {
            (None, 0) => {}
            (Some(ctrl), c_len) if c_len > 0 => {
                if ctrl.shape() != (g, t, c_len) {
                    return Err(DataError::InvalidDimensions(format!(
                        "controls の形状が不正です: expected=({g}, {t}, {c_len}), actual={:?}",
                        ctrl.shape()
                    )));
                }
                if !ctrl.all_finite() {
                    return Err(DataError::NonFiniteValue("controls".into()));
                }
            }
            (None, c_len) => {
                return Err(DataError::InvalidDimensions(format!(
                    "control_variables が {c_len} 件指定されていますが controls が None です"
                )));
            }
            (Some(_), 0) => {
                return Err(DataError::InvalidDimensions(
                    "controls が指定されていますが control_variables が空です".into(),
                ));
            }
            _ => unreachable!(),
        }

        // R&F チャネル検証
        match (&self.reach, &self.frequency, &self.rf_spend, r) {
            (None, None, None, 0) => {}
            (Some(reach), Some(freq), Some(spend), r_len) if r_len > 0 => {
                if reach.shape() != (g, tm, r_len) {
                    return Err(DataError::InvalidDimensions(format!(
                        "reach の形状が不正です: expected=({g}, {tm}, {r_len}), actual={:?}",
                        reach.shape()
                    )));
                }
                if freq.shape() != (g, tm, r_len) {
                    return Err(DataError::InvalidDimensions(format!(
                        "frequency の形状が不正です: expected=({g}, {tm}, {r_len}), actual={:?}",
                        freq.shape()
                    )));
                }
                if spend.shape() != (g, t, r_len) {
                    return Err(DataError::InvalidDimensions(format!(
                        "rf_spend の形状が不正です: expected=({g}, {t}, {r_len}), actual={:?}",
                        spend.shape()
                    )));
                }
                if !reach.all_finite() {
                    return Err(DataError::NonFiniteValue("reach".into()));
                }
                if !freq.all_finite() {
                    return Err(DataError::NonFiniteValue("frequency".into()));
                }
                if !spend.all_finite() {
                    return Err(DataError::NonFiniteValue("rf_spend".into()));
                }
                if reach.as_slice().iter().any(|&v| v < 0.0) {
                    return Err(DataError::ValidationError(
                        "reach に負の値が含まれています".into(),
                    ));
                }
                if freq.as_slice().iter().any(|&v| v < 0.0) {
                    return Err(DataError::ValidationError(
                        "frequency に負の値が含まれています".into(),
                    ));
                }
                if spend.as_slice().iter().any(|&v| v < 0.0) {
                    return Err(DataError::ValidationError(
                        "rf_spend に負の値が含まれています".into(),
                    ));
                }
            }
            _ => {
                return Err(DataError::InvalidDimensions(
                    "rf_channels と reach / frequency / rf_spend の指定が整合していません".into(),
                ));
            }
        }

        // オーガニック媒体検証
        match (&self.organic_media, o) {
            (None, 0) => {}
            (Some(om), o_len) if o_len > 0 => {
                if om.shape() != (g, tm, o_len) {
                    return Err(DataError::InvalidDimensions(format!(
                        "organic_media の形状が不正です: expected=({g}, {tm}, {o_len}), actual={:?}",
                        om.shape()
                    )));
                }
                if !om.all_finite() {
                    return Err(DataError::NonFiniteValue("organic_media".into()));
                }
                if om.as_slice().iter().any(|&v| v < 0.0) {
                    return Err(DataError::ValidationError(
                        "organic_media に負の値が含まれています".into(),
                    ));
                }
            }
            _ => {
                return Err(DataError::InvalidDimensions(
                    "organic_media_channels と organic_media の指定が整合していません".into(),
                ));
            }
        }

        // 非メディア施策検証
        match (&self.non_media_data, n) {
            (None, 0) => {}
            (Some(nm), n_len) if n_len > 0 => {
                if nm.shape() != (g, t, n_len) {
                    return Err(DataError::InvalidDimensions(format!(
                        "non_media_data の形状が不正です: expected=({g}, {t}, {n_len}), actual={:?}",
                        nm.shape()
                    )));
                }
                if !nm.all_finite() {
                    return Err(DataError::NonFiniteValue("non_media_data".into()));
                }
            }
            _ => {
                return Err(DataError::InvalidDimensions(
                    "non_media_treatments と non_media_data の指定が整合していません".into(),
                ));
            }
        }

        Ok(())
    }
}

fn ensure_unique(items: &[String], label: &str) -> Result<(), DataError> {
    let mut seen = HashSet::with_capacity(items.len());
    for item in items {
        if !seen.insert(item.as_str()) {
            return Err(DataError::ValidationError(format!(
                "{label} に重複したラベル '{item}' が含まれています"
            )));
        }
    }
    Ok(())
}
