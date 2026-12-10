//! `rust_meridian` Python 拡張モジュール（PyO3 バインディング）。
//!
//! Python 側から GIL を解放した状態で並列 NUTS 学習・収束診断・ROI/mROI 集計・
//! 予算最適化・対数事後確率/勾配評価を直接呼び出せるようにする。

use std::collections::HashMap;
use std::fs;
use std::sync::OnceLock;

use meridian_analysis::{
    BudgetScenario, FittedModel, GridConfig, ResponseGrid, analyze_posterior, optimize_budget,
};
use meridian_backend::{ConstrainedParams, CpuF64Backend, LogPosteriorBackend};
use meridian_data::{
    CsvSchema, InputData, MediaColumnSpec, OrganicMediaColumnSpec, RfColumnSpec,
    SyntheticChannelParams, SyntheticConfig, SyntheticRfChannelParams, generate_synthetic_dataset,
    load_csv_from_path,
};
use meridian_model::ModelSpec;
use meridian_sampler::{SampleConfig, sample_posterior, sample_prior};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

fn to_py_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

/// `mmm-studio` 互換の `data_config` JSON。
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DataConfigJson {
    coord_to_columns: CoordToColumnsJson,
    #[serde(default)]
    media_to_channel: HashMap<String, String>,
    #[serde(default)]
    media_spend_to_channel: HashMap<String, String>,
    #[serde(default)]
    reach_to_channel: HashMap<String, String>,
    #[serde(default)]
    frequency_to_channel: HashMap<String, String>,
    #[serde(default)]
    rf_spend_to_channel: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CoordToColumnsJson {
    geo: Option<String>,
    time: String,
    kpi: String,
    population: Option<String>,
    revenue_per_kpi: Option<String>,
    #[serde(default)]
    media: Vec<String>,
    #[serde(default)]
    media_spend: Vec<String>,
    #[serde(default)]
    controls: Vec<String>,
    #[serde(default)]
    reach: Vec<String>,
    #[serde(default)]
    frequency: Vec<String>,
    #[serde(default)]
    rf_spend: Vec<String>,
    #[serde(default)]
    organic_media: Vec<String>,
    #[serde(default)]
    non_media_treatments: Vec<String>,
}

impl DataConfigJson {
    fn to_csv_schema(&self) -> Result<CsvSchema, String> {
        let mut channel_to_media: HashMap<String, String> = HashMap::new();
        let mut channel_to_spend: HashMap<String, String> = HashMap::new();

        if !self.media_to_channel.is_empty() && !self.media_spend_to_channel.is_empty() {
            for (col, ch) in &self.media_to_channel {
                channel_to_media.insert(ch.clone(), col.clone());
            }
            for (col, ch) in &self.media_spend_to_channel {
                channel_to_spend.insert(ch.clone(), col.clone());
            }
        } else if self.coord_to_columns.media.len() == self.coord_to_columns.media_spend.len() {
            for (m_col, s_col) in self
                .coord_to_columns
                .media
                .iter()
                .zip(self.coord_to_columns.media_spend.iter())
            {
                channel_to_media.insert(m_col.clone(), m_col.clone());
                channel_to_spend.insert(m_col.clone(), s_col.clone());
            }
        } else {
            return Err("data_config の media / media_spend 列指定が整合していません".into());
        }

        let mut channel_names: Vec<String> = channel_to_media.keys().cloned().collect();
        channel_names.sort();

        let mut media_channels = Vec::with_capacity(channel_names.len());
        for ch in channel_names {
            let media_column = channel_to_media[&ch].clone();
            let spend_column = channel_to_spend
                .get(&ch)
                .cloned()
                .ok_or_else(|| format!("チャネル '{ch}' の media_spend 列がありません"))?;
            media_channels.push(MediaColumnSpec {
                channel_name: ch,
                media_column,
                spend_column,
            });
        }

        let mut rf_channels = Vec::new();
        if !self.reach_to_channel.is_empty()
            && !self.frequency_to_channel.is_empty()
            && !self.rf_spend_to_channel.is_empty()
        {
            let mut ch_to_reach: HashMap<String, String> = HashMap::new();
            let mut ch_to_freq: HashMap<String, String> = HashMap::new();
            let mut ch_to_spend: HashMap<String, String> = HashMap::new();
            for (col, ch) in &self.reach_to_channel {
                ch_to_reach.insert(ch.clone(), col.clone());
            }
            for (col, ch) in &self.frequency_to_channel {
                ch_to_freq.insert(ch.clone(), col.clone());
            }
            for (col, ch) in &self.rf_spend_to_channel {
                ch_to_spend.insert(ch.clone(), col.clone());
            }
            let mut rf_names: Vec<String> = ch_to_reach.keys().cloned().collect();
            rf_names.sort();
            for ch in rf_names {
                let reach_column = ch_to_reach[&ch].clone();
                let frequency_column = ch_to_freq
                    .get(&ch)
                    .cloned()
                    .ok_or_else(|| format!("R&F チャネル '{ch}' の frequency 列がありません"))?;
                let spend_column = ch_to_spend
                    .get(&ch)
                    .cloned()
                    .ok_or_else(|| format!("R&F チャネル '{ch}' の rf_spend 列がありません"))?;
                rf_channels.push(RfColumnSpec {
                    channel_name: ch,
                    reach_column,
                    frequency_column,
                    spend_column,
                });
            }
        } else if !self.coord_to_columns.reach.is_empty() {
            if self.coord_to_columns.reach.len() != self.coord_to_columns.frequency.len()
                || self.coord_to_columns.reach.len() != self.coord_to_columns.rf_spend.len()
            {
                return Err(
                    "data_config の reach / frequency / rf_spend 列数が一致しません".into(),
                );
            }
            for i in 0..self.coord_to_columns.reach.len() {
                rf_channels.push(RfColumnSpec {
                    channel_name: self.coord_to_columns.reach[i].clone(),
                    reach_column: self.coord_to_columns.reach[i].clone(),
                    frequency_column: self.coord_to_columns.frequency[i].clone(),
                    spend_column: self.coord_to_columns.rf_spend[i].clone(),
                });
            }
        }

        let organic_media_channels: Vec<OrganicMediaColumnSpec> = self
            .coord_to_columns
            .organic_media
            .iter()
            .map(|col| OrganicMediaColumnSpec {
                channel_name: col.clone(),
                media_column: col.clone(),
            })
            .collect();

        Ok(CsvSchema {
            geo_column: self.coord_to_columns.geo.clone(),
            time_column: self.coord_to_columns.time.clone(),
            kpi_column: self.coord_to_columns.kpi.clone(),
            population_column: self.coord_to_columns.population.clone(),
            revenue_per_kpi_column: self.coord_to_columns.revenue_per_kpi.clone(),
            media_channels,
            control_columns: self.coord_to_columns.controls.clone(),
            rf_channels,
            organic_media_channels,
            non_media_treatment_columns: self.coord_to_columns.non_media_treatments.clone(),
        })
    }
}

fn parse_data_and_spec(
    csv_path: &str,
    data_config_json: &str,
    spec_json: Option<&str>,
) -> Result<(InputData, ModelSpec), String> {
    let data_cfg: DataConfigJson = serde_json::from_str(data_config_json)
        .map_err(|e| format!("data_config JSON エラー: {e}"))?;
    let schema = data_cfg.to_csv_schema()?;
    let input = load_csv_from_path(csv_path, &schema).map_err(|e| e.to_string())?;

    let spec = match spec_json {
        Some(text) => ModelSpec::from_json_str(text)?,
        None => ModelSpec::default(),
    };
    Ok((input, spec))
}

/// Python 側へ公開する学習済みモデルハンドル。
#[pyclass(name = "FittedModel")]
pub struct PyFittedModel {
    inner: FittedModel,
    constrained_cache: OnceLock<Vec<Vec<ConstrainedParams>>>,
}

impl PyFittedModel {
    fn from_fitted(inner: FittedModel) -> Self {
        Self {
            inner,
            constrained_cache: OnceLock::new(),
        }
    }

    fn get_constrained(&self) -> Result<&[Vec<ConstrainedParams>], String> {
        if let Some(cached) = self.constrained_cache.get() {
            return Ok(cached.as_slice());
        }
        let draws = self.inner.constrained_draws().map_err(|e| e.to_string())?;
        let _ = self.constrained_cache.set(draws);
        Ok(self.constrained_cache.get().unwrap().as_slice())
    }
}

#[pymethods]
impl PyFittedModel {
    /// JSON ファイルから学習済みモデルを読み込む。
    #[staticmethod]
    fn load_json(path: &str) -> PyResult<Self> {
        let inner = FittedModel::load_json(path).map_err(to_py_err)?;
        Ok(Self::from_fitted(inner))
    }

    /// 学習済みモデルを JSON ファイルへ保存する。
    fn save_json(&self, path: &str) -> PyResult<()> {
        self.inner.save_json(path).map_err(to_py_err)
    }

    /// 全チェーン合計の発散回数を返す。
    fn total_divergences(&self) -> usize {
        self.inner.trace.total_divergences()
    }

    /// 収束診断・ROI/mROI/貢献度の分析レポートを JSON 文字列として返す（GIL 解放）。
    #[pyo3(signature = (marginal_step = 0.01))]
    fn analyze_json(&self, py: Python<'_>, marginal_step: f64) -> PyResult<String> {
        py.detach(|| {
            let constrained = self.get_constrained().map_err(to_py_err)?;
            let report = analyze_posterior(
                &self.inner.input,
                &self.inner.spec,
                constrained,
                self.inner.trace.total_divergences(),
                None,
                marginal_step,
            )
            .map_err(to_py_err)?;
            report.to_json().map_err(to_py_err)
        })
    }

    /// `mmm-studio` 互換の `channel_metrics.csv` 文字列を返す（GIL 解放）。
    #[pyo3(signature = (marginal_step = 0.01))]
    fn channel_metrics_csv(&self, py: Python<'_>, marginal_step: f64) -> PyResult<String> {
        py.detach(|| {
            let constrained = self.get_constrained().map_err(to_py_err)?;
            let report = analyze_posterior(
                &self.inner.input,
                &self.inner.spec,
                constrained,
                self.inner.trace.total_divergences(),
                None,
                marginal_step,
            )
            .map_err(to_py_err)?;
            Ok(report.to_channel_metrics_csv())
        })
    }

    /// 応答グリッド事前計算と予算最適化を実行し、結果 JSON 文字列を返す（GIL 解放）。
    #[pyo3(signature = (
        fixed_budget = None,
        target_roi = None,
        target_mroi = None,
        step = 0.02,
        min_multiplier = 0.0,
        max_multiplier = 2.0,
        budget_bins = 1000
    ))]
    #[allow(clippy::too_many_arguments)]
    fn optimize_json(
        &self,
        py: Python<'_>,
        fixed_budget: Option<f64>,
        target_roi: Option<f64>,
        target_mroi: Option<f64>,
        step: f64,
        min_multiplier: f64,
        max_multiplier: f64,
        budget_bins: usize,
    ) -> PyResult<String> {
        py.detach(|| {
            let constrained = self.get_constrained().map_err(to_py_err)?;
            let grid = ResponseGrid::build(
                &self.inner.input,
                &self.inner.spec,
                constrained,
                None,
                GridConfig {
                    min_multiplier,
                    max_multiplier,
                    multiplier_step: step,
                    start_time_idx: 0,
                    end_time_idx: None,
                },
            )
            .map_err(to_py_err)?;

            let scenario = if let Some(b) = fixed_budget {
                BudgetScenario::FixedBudget { total_budget: b }
            } else if let Some(roi) = target_roi {
                BudgetScenario::FlexibleTargetRoi { min_roi: roi }
            } else if let Some(mroi) = target_mroi {
                BudgetScenario::FlexibleTargetMroi { min_mroi: mroi }
            } else {
                BudgetScenario::FixedBudget {
                    total_budget: grid.historical_total_spend(),
                }
            };

            let res = optimize_budget(&grid, scenario, budget_bins).map_err(to_py_err)?;
            serde_json::to_string_pretty(&res).map_err(to_py_err)
        })
    }
}

/// CSV と `mmm-studio` 互換 `data_config` JSON から並列 NUTS 学習を実行する（GIL 解放）。
#[pyfunction]
#[pyo3(signature = (
    csv_path,
    data_config_json,
    spec_json = None,
    chains = 4,
    warmup = 300,
    draws = 300,
    max_tree_depth = 10,
    target_accept = 0.85,
    seed = 42
))]
#[allow(clippy::too_many_arguments)]
fn fit_csv(
    py: Python<'_>,
    csv_path: &str,
    data_config_json: &str,
    spec_json: Option<&str>,
    chains: usize,
    warmup: usize,
    draws: usize,
    max_tree_depth: u64,
    target_accept: f64,
    seed: u64,
) -> PyResult<PyFittedModel> {
    let csv_path = csv_path.to_string();
    let data_config_json = data_config_json.to_string();
    let spec_json = spec_json.map(|s| s.to_string());

    py.detach(move || {
        let (input, spec) = parse_data_and_spec(&csv_path, &data_config_json, spec_json.as_deref())
            .map_err(to_py_err)?;
        let backend = CpuF64Backend::new(&input, spec.clone(), None).map_err(to_py_err)?;
        let trace = sample_posterior(
            &backend,
            SampleConfig {
                n_chains: chains,
                n_warmup: warmup,
                n_draws: draws,
                max_tree_depth,
                target_accept_prob: target_accept,
                seed,
            },
        )
        .map_err(to_py_err)?;
        Ok(PyFittedModel::from_fitted(FittedModel::new(
            input, spec, trace,
        )))
    })
}

/// 比較検証用: 非制約パラメータ空間の次元数を返す。
#[pyfunction]
#[pyo3(signature = (csv_path, data_config_json, spec_json = None))]
fn model_dim(csv_path: &str, data_config_json: &str, spec_json: Option<&str>) -> PyResult<usize> {
    let (input, spec) =
        parse_data_and_spec(csv_path, data_config_json, spec_json).map_err(to_py_err)?;
    let backend = CpuF64Backend::new(&input, spec, None).map_err(to_py_err)?;
    Ok(backend.dim())
}

/// 比較検証用: 任意の非制約位置 `position` における `(logp, grad)` を返す。
#[pyfunction]
#[pyo3(signature = (csv_path, data_config_json, position, spec_json = None))]
fn eval_logp_and_grad(
    csv_path: &str,
    data_config_json: &str,
    position: Vec<f64>,
    spec_json: Option<&str>,
) -> PyResult<(f64, Vec<f64>)> {
    let (input, spec) =
        parse_data_and_spec(csv_path, data_config_json, spec_json).map_err(to_py_err)?;
    let backend = CpuF64Backend::new(&input, spec, None).map_err(to_py_err)?;
    let mut grad = vec![0.0; backend.dim()];
    let logp = backend
        .logp_and_grad(&position, &mut grad)
        .map_err(to_py_err)?;
    Ok((logp, grad))
}

/// 合成データ CSV と `mmm-studio` 互換 `data_config.json` を生成し、真の ROI 情報を JSON 文字列で返す。
#[pyfunction]
#[pyo3(signature = (
    out_csv,
    out_data_config,
    geos = 4,
    times = 40,
    seed = 42,
    n_media = 2,
    n_controls = 1,
    n_rf = 0,
    n_organic = 0,
    n_non_media = 0
))]
#[allow(clippy::too_many_arguments)]
fn generate_sample_csv(
    out_csv: &str,
    out_data_config: &str,
    geos: usize,
    times: usize,
    seed: u64,
    n_media: usize,
    n_controls: usize,
    n_rf: usize,
    n_organic: usize,
    n_non_media: usize,
) -> PyResult<String> {
    let channels: Vec<SyntheticChannelParams> = (0..n_media)
        .map(|i| SyntheticChannelParams {
            name: format!("channel_{i}"),
            alpha: (0.3 + 0.12 * (i as f64)).min(0.85),
            ec: 0.9 + 0.15 * (i as f64),
            slope: 1.0,
            beta: (0.6 - 0.08 * (i as f64)).max(0.2),
            unit_cost: 1.0 + 0.25 * (i as f64),
        })
        .collect();
    let rf_channels: Vec<SyntheticRfChannelParams> = (0..n_rf)
        .map(|i| SyntheticRfChannelParams {
            name: format!("rf_channel_{i}"),
            alpha: (0.35 + 0.15 * (i as f64)).min(0.8),
            ec: 2.0 + 0.3 * (i as f64),
            slope: 1.0,
            beta: 0.45,
            unit_cost: 0.8 + 0.2 * (i as f64),
        })
        .collect();

    let ds = generate_synthetic_dataset(SyntheticConfig {
        n_geos: geos,
        n_times: times,
        channels,
        n_controls,
        rf_channels,
        n_organic_media: n_organic,
        n_non_media_treatments: n_non_media,
        seed,
        ..Default::default()
    })
    .map_err(to_py_err)?;

    let inp = &ds.input;
    let mut csv = String::from("geo,time,kpi,population");
    for ch in &inp.media_channels {
        csv.push_str(&format!(",{ch}_imp,{ch}_spend"));
    }
    for ctrl in &inp.control_variables {
        csv.push_str(&format!(",{ctrl}"));
    }
    for rch in &inp.rf_channels {
        csv.push_str(&format!(",{rch}_reach,{rch}_freq,{rch}_spend"));
    }
    for och in &inp.organic_media_channels {
        csv.push_str(&format!(",{och}"));
    }
    for nm in &inp.non_media_treatments {
        csv.push_str(&format!(",{nm}"));
    }
    csv.push('\n');

    for gi in 0..inp.n_geos() {
        for ti in 0..inp.n_times() {
            csv.push_str(&format!(
                "{},{},{:.6},{:.2}",
                inp.geos[gi],
                inp.times[ti],
                inp.kpi.get(gi, ti),
                inp.population[gi]
            ));
            for mi in 0..inp.n_media_channels() {
                csv.push_str(&format!(
                    ",{:.6},{:.6}",
                    inp.media.get(gi, ti, mi),
                    inp.media_spend.get(gi, ti, mi)
                ));
            }
            if let Some(ctrl) = &inp.controls {
                for ci in 0..inp.n_controls() {
                    csv.push_str(&format!(",{:.6}", ctrl.get(gi, ti, ci)));
                }
            }
            if let (Some(rc), Some(fr), Some(sp)) = (&inp.reach, &inp.frequency, &inp.rf_spend) {
                for ri in 0..inp.n_rf_channels() {
                    csv.push_str(&format!(
                        ",{:.6},{:.6},{:.6}",
                        rc.get(gi, ti, ri),
                        fr.get(gi, ti, ri),
                        sp.get(gi, ti, ri)
                    ));
                }
            }
            if let Some(om) = &inp.organic_media {
                for oi in 0..inp.n_organic_media_channels() {
                    csv.push_str(&format!(",{:.6}", om.get(gi, ti, oi)));
                }
            }
            if let Some(nm) = &inp.non_media_data {
                for ni in 0..inp.n_non_media_treatments() {
                    csv.push_str(&format!(",{:.6}", nm.get(gi, ti, ni)));
                }
            }
            csv.push('\n');
        }
    }
    fs::write(out_csv, csv).map_err(to_py_err)?;

    let mut media_to_channel = HashMap::new();
    let mut media_spend_to_channel = HashMap::new();
    let mut media_cols = Vec::new();
    let mut spend_cols = Vec::new();
    for ch in &inp.media_channels {
        let m_col = format!("{ch}_imp");
        let s_col = format!("{ch}_spend");
        media_to_channel.insert(m_col.clone(), ch.clone());
        media_spend_to_channel.insert(s_col.clone(), ch.clone());
        media_cols.push(m_col);
        spend_cols.push(s_col);
    }

    let mut reach_to_channel = HashMap::new();
    let mut frequency_to_channel = HashMap::new();
    let mut rf_spend_to_channel = HashMap::new();
    let mut reach_cols = Vec::new();
    let mut freq_cols = Vec::new();
    let mut rf_spend_cols = Vec::new();
    for rch in &inp.rf_channels {
        let rc_col = format!("{rch}_reach");
        let fr_col = format!("{rch}_freq");
        let sp_col = format!("{rch}_spend");
        reach_to_channel.insert(rc_col.clone(), rch.clone());
        frequency_to_channel.insert(fr_col.clone(), rch.clone());
        rf_spend_to_channel.insert(sp_col.clone(), rch.clone());
        reach_cols.push(rc_col);
        freq_cols.push(fr_col);
        rf_spend_cols.push(sp_col);
    }

    let cfg = DataConfigJson {
        coord_to_columns: CoordToColumnsJson {
            geo: Some("geo".into()),
            time: "time".into(),
            kpi: "kpi".into(),
            population: Some("population".into()),
            revenue_per_kpi: None,
            media: media_cols,
            media_spend: spend_cols,
            controls: inp.control_variables.clone(),
            reach: reach_cols,
            frequency: freq_cols,
            rf_spend: rf_spend_cols,
            organic_media: inp.organic_media_channels.clone(),
            non_media_treatments: inp.non_media_treatments.clone(),
        },
        media_to_channel,
        media_spend_to_channel,
        reach_to_channel,
        frequency_to_channel,
        rf_spend_to_channel,
    };
    let cfg_json = serde_json::to_string_pretty(&cfg).map_err(to_py_err)?;
    fs::write(out_data_config, cfg_json).map_err(to_py_err)?;

    let truth = serde_json::json!({
        "channels": inp.media_channels,
        "true_roi_m": ds.true_roi_m,
        "true_alpha_m": ds.config.channels.iter().map(|c| c.alpha).collect::<Vec<_>>(),
    });
    serde_json::to_string_pretty(&truth).map_err(to_py_err)
}

/// 事前分布から独立サンプルを生成し、チャネル別 ROI 等の事前サンプルを JSON 文字列で返す（GIL 解放）。
#[pyfunction]
#[pyo3(signature = (csv_path, data_config_json, spec_json = None, n_draws = 500, seed = 42))]
fn sample_prior_json(
    py: Python<'_>,
    csv_path: &str,
    data_config_json: &str,
    spec_json: Option<&str>,
    n_draws: usize,
    seed: u64,
) -> PyResult<String> {
    let csv_path = csv_path.to_string();
    let data_config_json = data_config_json.to_string();
    let spec_json = spec_json.map(|s| s.to_string());

    py.detach(move || {
        let (input, spec) = parse_data_and_spec(&csv_path, &data_config_json, spec_json.as_deref())
            .map_err(to_py_err)?;
        let backend = CpuF64Backend::new(&input, spec, None).map_err(to_py_err)?;
        let draws = sample_prior(&backend, n_draws, seed).map_err(to_py_err)?;
        serde_json::to_string(&draws).map_err(to_py_err)
    })
}

#[pymodule]
fn rust_meridian(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFittedModel>()?;
    m.add_function(wrap_pyfunction!(fit_csv, m)?)?;
    m.add_function(wrap_pyfunction!(sample_prior_json, m)?)?;
    m.add_function(wrap_pyfunction!(model_dim, m)?)?;
    m.add_function(wrap_pyfunction!(eval_logp_and_grad, m)?)?;
    m.add_function(wrap_pyfunction!(generate_sample_csv, m)?)?;
    Ok(())
}
