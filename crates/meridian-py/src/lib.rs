//! `rust_meridian` Python 拡張モジュール（PyO3 バインディング）。
//!
//! Python 側から GIL を解放した状態で並列 NUTS 学習・収束診断・ROI/mROI 集計・
//! 予算最適化・対数事後確率/勾配評価を直接呼び出せるようにする。

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use meridian_analysis::{
    AnalysisReport, BudgetScenario, FittedModel, GridConfig, ResponseGrid, analyze_posterior,
    optimize_budget,
};
use meridian_backend::{ConstrainedParams, CpuF64Backend, LogPosteriorBackend};
use meridian_data::{
    DataConfigJson, InputData, SyntheticChannelParams, SyntheticConfig, SyntheticRfChannelParams,
    generate_synthetic_dataset, load_csv_from_path, write_input_data_csv_and_config,
};
use meridian_model::ModelSpec;
use meridian_sampler::{SampleConfig, sample_posterior, sample_prior};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn to_py_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn parse_data_and_spec(
    csv_path: &str,
    data_config_json: &str,
    spec_json: Option<&str>,
) -> Result<(InputData, ModelSpec), String> {
    let data_cfg = DataConfigJson::from_json_str(data_config_json).map_err(|e| e.to_string())?;
    let schema = data_cfg.to_csv_schema().map_err(|e| e.to_string())?;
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
    analysis_cache: Mutex<Option<(u64, AnalysisReport)>>,
}

impl PyFittedModel {
    fn from_fitted(inner: FittedModel) -> Self {
        Self {
            inner,
            constrained_cache: OnceLock::new(),
            analysis_cache: Mutex::new(None),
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

    fn with_analysis<T>(
        &self,
        marginal_step: f64,
        f: impl FnOnce(&AnalysisReport) -> Result<T, String>,
    ) -> Result<T, String> {
        let key = marginal_step.to_bits();
        {
            let guard = self
                .analysis_cache
                .lock()
                .map_err(|_| "analysis_cache lock poisoned".to_string())?;
            if let Some((cached_key, ref report)) = *guard
                && cached_key == key
            {
                return f(report);
            }
        }
        let constrained = self.get_constrained()?;
        let report = analyze_posterior(
            &self.inner.input,
            &self.inner.spec,
            constrained,
            self.inner.trace.total_divergences(),
            None,
            marginal_step,
        )
        .map_err(|e| e.to_string())?;
        let out = f(&report)?;
        if let Ok(mut guard) = self.analysis_cache.lock() {
            *guard = Some((key, report));
        }
        Ok(out)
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

    /// 制約空間の事後サンプル（`chains x draws`）と座標名を JSON 文字列として返す（ArviZ / xarray 連携用、GIL 解放）。
    fn posterior_draws_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let constrained = self.get_constrained().map_err(to_py_err)?;
            let payload = serde_json::json!({
                "geos": self.inner.input.geos,
                "media_channels": self.inner.input.media_channels,
                "control_variables": self.inner.input.control_variables,
                "rf_channels": self.inner.input.rf_channels,
                "organic_media_channels": self.inner.input.organic_media_channels,
                "non_media_treatments": self.inner.input.non_media_treatments,
                "chains": constrained,
            });
            serde_json::to_string(&payload).map_err(to_py_err)
        })
    }

    /// 収束診断・ROI/mROI/貢献度の分析レポートを JSON 文字列として返す（GIL 解放）。
    #[pyo3(signature = (marginal_step = 0.01))]
    fn analyze_json(&self, py: Python<'_>, marginal_step: f64) -> PyResult<String> {
        py.detach(|| {
            self.with_analysis(marginal_step, |report| {
                report.to_json().map_err(|e| e.to_string())
            })
            .map_err(to_py_err)
        })
    }

    /// `channel_metrics.csv` 文字列（90% 信用区間）を返す（GIL 解放）。
    #[pyo3(signature = (marginal_step = 0.01))]
    fn channel_metrics_csv(&self, py: Python<'_>, marginal_step: f64) -> PyResult<String> {
        py.detach(|| {
            self.with_analysis(marginal_step, |report| Ok(report.to_channel_metrics_csv()))
                .map_err(to_py_err)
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

/// CSV と Meridian 互換 `data_config` JSON から並列 NUTS 学習を実行する（GIL 解放）。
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

/// 合成データ CSV と Meridian 互換 `data_config.json` を生成し、真の ROI 情報を JSON 文字列で返す。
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

    write_input_data_csv_and_config(&ds.input, out_csv, Some(Path::new(out_data_config)))
        .map_err(to_py_err)?;

    let truth = serde_json::json!({
        "channels": ds.input.media_channels,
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
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFittedModel>()?;
    m.add_function(wrap_pyfunction!(fit_csv, m)?)?;
    m.add_function(wrap_pyfunction!(sample_prior_json, m)?)?;
    m.add_function(wrap_pyfunction!(model_dim, m)?)?;
    m.add_function(wrap_pyfunction!(eval_logp_and_grad, m)?)?;
    m.add_function(wrap_pyfunction!(generate_sample_csv, m)?)?;
    Ok(())
}
