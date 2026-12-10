//! Meridian の 2 段階前処理スケーリング（人口スケーリング、標準化、非ゼロ中央値スケーリング）と逆変換。

use serde::{Deserialize, Serialize};

use crate::{Array2D, Array3D, DataError, InputData};

/// 成果指標（KPI）の人口スケーリングおよび標準化を行う変換器。
///
/// - 順変換: `y_{g,t} = (Y_{g,t} / p_g - mean) / std`
/// - 逆変換: `Y_{g,t} = (y_{g,t} * std + mean) * p_g`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KpiTransformer {
    pub population: Vec<f64>,
    pub mean: f64,
    pub std: f64,
}

impl KpiTransformer {
    /// 生の KPI `(G, T)` と地域人口 `(G,)` から変換器を学習する。
    pub fn fit(kpi: &Array2D, population: &[f64]) -> Result<Self, DataError> {
        let (g, t) = kpi.shape();
        if population.len() != g {
            return Err(DataError::InvalidDimensions(format!(
                "KpiTransformer: population 長さ ({}) が kpi 地域数 ({g}) と一致しません",
                population.len()
            )));
        }
        let n = (g * t) as f64;
        if n == 0.0 {
            return Err(DataError::InvalidDimensions("KPI が空です".into()));
        }

        let mut sum = 0.0;
        for gi in 0..g {
            let pop = population[gi];
            if pop <= 0.0 || !pop.is_finite() {
                return Err(DataError::ValidationError(format!(
                    "population[{gi}] が正の有限値ではありません: {pop}"
                )));
            }
            for ti in 0..t {
                sum += kpi.get(gi, ti) / pop;
            }
        }
        let mean = sum / n;

        let mut var_sum = 0.0;
        for gi in 0..g {
            let pop = population[gi];
            for ti in 0..t {
                let diff = kpi.get(gi, ti) / pop - mean;
                var_sum += diff * diff;
            }
        }
        let std = (var_sum / n).sqrt();
        if std == 0.0 || !std.is_finite() {
            return Err(DataError::ValidationError(
                "人口スケーリング後の KPI の標準偏差が 0 です（定数 KPI は学習できません）".into(),
            ));
        }

        Ok(Self {
            population: population.to_vec(),
            mean,
            std,
        })
    }

    /// 生の KPI `(G, T)` を標準化空間へ変換する。
    pub fn forward(&self, kpi: &Array2D) -> Result<Array2D, DataError> {
        let (g, t) = kpi.shape();
        if g != self.population.len() {
            return Err(DataError::InvalidDimensions(format!(
                "KpiTransformer::forward: 地域数不一致 expected={}, actual={g}",
                self.population.len()
            )));
        }
        let mut out = Array2D::zeros(g, t);
        for gi in 0..g {
            let pop = self.population[gi];
            for ti in 0..t {
                let v = (kpi.get(gi, ti) / pop - self.mean) / self.std;
                out.set(gi, ti, v);
            }
        }
        Ok(out)
    }

    /// 標準化空間の KPI `(G, T)` を元のスケールへ逆変換する。
    pub fn inverse(&self, scaled_kpi: &Array2D) -> Result<Array2D, DataError> {
        let (g, t) = scaled_kpi.shape();
        if g != self.population.len() {
            return Err(DataError::InvalidDimensions(format!(
                "KpiTransformer::inverse: 地域数不一致 expected={}, actual={g}",
                self.population.len()
            )));
        }
        let mut out = Array2D::zeros(g, t);
        for gi in 0..g {
            let pop = self.population[gi];
            for ti in 0..t {
                let v = (scaled_kpi.get(gi, ti) * self.std + self.mean) * pop;
                out.set(gi, ti, v);
            }
        }
        Ok(out)
    }

    /// 増分効果（切片 `mean` を含まない差分値）を元の KPI スケールへ戻す。
    pub fn inverse_incremental(&self, scaled_delta: &Array2D) -> Result<Array2D, DataError> {
        let (g, t) = scaled_delta.shape();
        if g != self.population.len() {
            return Err(DataError::InvalidDimensions(format!(
                "KpiTransformer::inverse_incremental: 地域数不一致 expected={}, actual={g}",
                self.population.len()
            )));
        }
        let mut out = Array2D::zeros(g, t);
        for gi in 0..g {
            let scale = self.std * self.population[gi];
            for ti in 0..t {
                out.set(gi, ti, scaled_delta.get(gi, ti) * scale);
            }
        }
        Ok(out)
    }
}

/// 統制変数 `(G, T, C)` の任意人口スケーリングと標準化を行う変換器。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlTransformer {
    pub population: Vec<f64>,
    /// 各統制変数に人口スケーリングを適用するか（長さ `C`）。
    pub population_scaled: Vec<bool>,
    /// 各統制変数の平均（長さ `C`）。
    pub means: Vec<f64>,
    /// 各統制変数の標準偏差（長さ `C`、定数変数の場合は `1.0`）。
    pub stds: Vec<f64>,
}

impl ControlTransformer {
    /// 統制変数 `(G, T, C)` から変換器を学習する。
    pub fn fit(
        controls: &Array3D,
        population: &[f64],
        population_scaled: Option<&[bool]>,
    ) -> Result<Self, DataError> {
        let (g, t, c) = controls.shape();
        if population.len() != g {
            return Err(DataError::InvalidDimensions(format!(
                "ControlTransformer: population 長さ ({}) が地域数 ({g}) と一致しません",
                population.len()
            )));
        }
        let pop_flags = match population_scaled {
            Some(flags) => {
                if flags.len() != c {
                    return Err(DataError::InvalidDimensions(format!(
                        "population_scaled 長さ ({}) が統制変数数 ({c}) と一致しません",
                        flags.len()
                    )));
                }
                flags.to_vec()
            }
            None => vec![false; c],
        };

        let n = (g * t) as f64;
        let mut means = Vec::with_capacity(c);
        let mut stds = Vec::with_capacity(c);

        for ci in 0..c {
            let use_pop = pop_flags[ci];
            let mut sum = 0.0;
            for gi in 0..g {
                let denom = if use_pop { population[gi] } else { 1.0 };
                for ti in 0..t {
                    sum += controls.get(gi, ti, ci) / denom;
                }
            }
            let mean = sum / n;

            let mut var_sum = 0.0;
            for gi in 0..g {
                let denom = if use_pop { population[gi] } else { 1.0 };
                for ti in 0..t {
                    let diff = controls.get(gi, ti, ci) / denom - mean;
                    var_sum += diff * diff;
                }
            }
            let std = (var_sum / n).sqrt();
            means.push(mean);
            // 定数統制変数はゼロ割りを避けるため std = 1.0 とする（変換後は 0.0）
            stds.push(if std > 0.0 { std } else { 1.0 });
        }

        Ok(Self {
            population: population.to_vec(),
            population_scaled: pop_flags,
            means,
            stds,
        })
    }

    /// 統制変数 `(G, T, C)` を標準化空間へ変換する。
    pub fn forward(&self, controls: &Array3D) -> Result<Array3D, DataError> {
        let (g, t, c) = controls.shape();
        if g != self.population.len() || c != self.means.len() {
            return Err(DataError::InvalidDimensions(format!(
                "ControlTransformer::forward: 形状不一致 expected=({}, _, {}), actual=({g}, {t}, {c})",
                self.population.len(),
                self.means.len()
            )));
        }
        let mut out = Array3D::zeros(g, t, c);
        for gi in 0..g {
            for ti in 0..t {
                for ci in 0..c {
                    let denom = if self.population_scaled[ci] {
                        self.population[gi]
                    } else {
                        1.0
                    };
                    let v = (controls.get(gi, ti, ci) / denom - self.means[ci]) / self.stds[ci];
                    out.set(gi, ti, ci, v);
                }
            }
        }
        Ok(out)
    }

    /// 標準化空間の統制変数 `(G, T, C)` を元のスケールへ逆変換する。
    pub fn inverse(&self, scaled_controls: &Array3D) -> Result<Array3D, DataError> {
        let (g, t, c) = scaled_controls.shape();
        if g != self.population.len() || c != self.means.len() {
            return Err(DataError::InvalidDimensions(format!(
                "ControlTransformer::inverse: 形状不一致 expected=({}, _, {}), actual=({g}, {t}, {c})",
                self.population.len(),
                self.means.len()
            )));
        }
        let mut out = Array3D::zeros(g, t, c);
        for gi in 0..g {
            for ti in 0..t {
                for ci in 0..c {
                    let mul = if self.population_scaled[ci] {
                        self.population[gi]
                    } else {
                        1.0
                    };
                    let v =
                        (scaled_controls.get(gi, ti, ci) * self.stds[ci] + self.means[ci]) * mul;
                    out.set(gi, ti, ci, v);
                }
            }
        }
        Ok(out)
    }
}

/// メディア投下量 `(G, T_m, M)` の人口スケーリングおよび非ゼロ中央値スケーリングを行う変換器。
///
/// - 順変換: `x_scaled_{g,t,m} = (x_{g,t,m} / p_g) / median_nonzero_m`
/// - 逆変換: `x_{g,t,m} = x_scaled_{g,t,m} * median_nonzero_m * p_g`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaTransformer {
    pub population: Vec<f64>,
    /// 各チャネルの 1 人あたり非ゼロ中央値 `d_m`（全ゼロのチャネルは `1.0`）。
    pub medians: Vec<f64>,
}

impl MediaTransformer {
    /// メディア投下量 `(G, T_m, M)` と地域人口 `(G,)` から変換器を学習する。
    pub fn fit(media: &Array3D, population: &[f64]) -> Result<Self, DataError> {
        let (g, tm, m) = media.shape();
        if population.len() != g {
            return Err(DataError::InvalidDimensions(format!(
                "MediaTransformer: population 長さ ({}) が地域数 ({g}) と一致しません",
                population.len()
            )));
        }

        let mut medians = Vec::with_capacity(m);
        for mi in 0..m {
            let mut positives = Vec::with_capacity(g * tm);
            for gi in 0..g {
                let pop = population[gi];
                for ti in 0..tm {
                    let pc = media.get(gi, ti, mi) / pop;
                    if pc > 0.0 {
                        positives.push(pc);
                    }
                }
            }
            let med = if positives.is_empty() {
                // すべてゼロのチャネルはゼロ割りを防ぐため 1.0 を設定
                1.0
            } else {
                positives.sort_by(|a, b| a.total_cmp(b));
                let len = positives.len();
                if len % 2 == 1 {
                    positives[len / 2]
                } else {
                    0.5 * (positives[len / 2 - 1] + positives[len / 2])
                }
            };
            medians.push(med);
        }

        Ok(Self {
            population: population.to_vec(),
            medians,
        })
    }

    /// 生のメディア投下量 `(G, T_m, M)` を中央値スケーリング空間へ変換する。
    pub fn forward(&self, media: &Array3D) -> Result<Array3D, DataError> {
        let (g, tm, m) = media.shape();
        if g != self.population.len() || m != self.medians.len() {
            return Err(DataError::InvalidDimensions(format!(
                "MediaTransformer::forward: 形状不一致 expected=({}, _, {}), actual=({g}, {tm}, {m})",
                self.population.len(),
                self.medians.len()
            )));
        }
        let mut out = Array3D::zeros(g, tm, m);
        for gi in 0..g {
            let pop = self.population[gi];
            for ti in 0..tm {
                for mi in 0..m {
                    let v = (media.get(gi, ti, mi) / pop) / self.medians[mi];
                    out.set(gi, ti, mi, v);
                }
            }
        }
        Ok(out)
    }

    /// 中央値スケーリング空間のメディア投下量を元のスケールへ逆変換する。
    pub fn inverse(&self, scaled_media: &Array3D) -> Result<Array3D, DataError> {
        let (g, tm, m) = scaled_media.shape();
        if g != self.population.len() || m != self.medians.len() {
            return Err(DataError::InvalidDimensions(format!(
                "MediaTransformer::inverse: 形状不一致 expected=({}, _, {}), actual=({g}, {tm}, {m})",
                self.population.len(),
                self.medians.len()
            )));
        }
        let mut out = Array3D::zeros(g, tm, m);
        for gi in 0..g {
            let pop = self.population[gi];
            for ti in 0..tm {
                for mi in 0..m {
                    let v = scaled_media.get(gi, ti, mi) * self.medians[mi] * pop;
                    out.set(gi, ti, mi, v);
                }
            }
        }
        Ok(out)
    }
}

/// `InputData` に対して前処理を一括適用した結果と各変換器のセット。
#[derive(Debug, Clone)]
pub struct ScaledInputData {
    pub kpi_scaled: Array2D,
    pub media_scaled: Array3D,
    pub controls_scaled: Option<Array3D>,
    pub reach_scaled: Option<Array3D>,
    pub frequency_raw: Option<Array3D>,
    pub organic_media_scaled: Option<Array3D>,
    pub non_media_scaled: Option<Array3D>,
    pub kpi_transformer: KpiTransformer,
    pub media_transformer: MediaTransformer,
    pub control_transformer: Option<ControlTransformer>,
    pub reach_transformer: Option<MediaTransformer>,
    pub organic_media_transformer: Option<MediaTransformer>,
    pub non_media_transformer: Option<ControlTransformer>,
}

impl ScaledInputData {
    /// `InputData` を検証し、Meridian 仕様の 2 段階前処理を一括適用する。
    pub fn from_input(
        input: &InputData,
        population_scaled_controls: Option<&[bool]>,
    ) -> Result<Self, DataError> {
        input.validate()?;

        let kpi_transformer = KpiTransformer::fit(&input.kpi, &input.population)?;
        let kpi_scaled = kpi_transformer.forward(&input.kpi)?;

        let media_transformer = MediaTransformer::fit(&input.media, &input.population)?;
        let media_scaled = media_transformer.forward(&input.media)?;

        let (control_transformer, controls_scaled) = match &input.controls {
            Some(ctrl) => {
                let tr =
                    ControlTransformer::fit(ctrl, &input.population, population_scaled_controls)?;
                let scaled = tr.forward(ctrl)?;
                (Some(tr), Some(scaled))
            }
            None => (None, None),
        };

        let (reach_transformer, reach_scaled) = match &input.reach {
            Some(reach) => {
                let tr = MediaTransformer::fit(reach, &input.population)?;
                let scaled = tr.forward(reach)?;
                (Some(tr), Some(scaled))
            }
            None => (None, None),
        };
        // 接触頻度（Frequency）は既に 1 人あたりの平均接触回数であるためスケーリングせず保持
        let frequency_raw = input.frequency.clone();

        let (organic_media_transformer, organic_media_scaled) = match &input.organic_media {
            Some(om) => {
                let tr = MediaTransformer::fit(om, &input.population)?;
                let scaled = tr.forward(om)?;
                (Some(tr), Some(scaled))
            }
            None => (None, None),
        };

        let (non_media_transformer, non_media_scaled) = match &input.non_media_data {
            Some(nm) => {
                let tr = ControlTransformer::fit(nm, &input.population, None)?;
                let scaled = tr.forward(nm)?;
                (Some(tr), Some(scaled))
            }
            None => (None, None),
        };

        Ok(Self {
            kpi_scaled,
            media_scaled,
            controls_scaled,
            reach_scaled,
            frequency_raw,
            organic_media_scaled,
            non_media_scaled,
            kpi_transformer,
            media_transformer,
            control_transformer,
            reach_transformer,
            organic_media_transformer,
            non_media_transformer,
        })
    }
}
