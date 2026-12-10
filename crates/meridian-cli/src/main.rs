//! `rust-meridian` CLI エントリポイント（`generate-sample` / `fit` / `analyze` / `optimize`）。
//!
//! `mmm-studio` の `data_config` JSON および `resolved_config` JSON からの読み込みと、
//! `channel_metrics.csv`・診断 JSON・予算最適化 JSON の出力に対応する。

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use meridian_analysis::{
    BudgetScenario, FittedModel, GridConfig, ResponseGrid, analyze_posterior, optimize_budget,
};
use meridian_backend::CpuF64Backend;
use meridian_data::{
    CsvSchema, MediaColumnSpec, OrganicMediaColumnSpec, RfColumnSpec, SyntheticConfig,
    generate_synthetic_dataset, load_csv_from_path,
};
use meridian_model::ModelSpec;
use meridian_sampler::{SampleConfig, sample_posterior};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
enum CliError {
    #[error("引数エラー: {0}")]
    Args(String),

    #[error("I/O エラー: {0}")]
    Io(String),

    #[error("JSON パースエラー: {0}")]
    Json(String),

    #[error("実行エラー: {0}")]
    Runtime(String),
}

/// `mmm-studio` の `data_config` 互換 JSON 構造。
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
    fn to_csv_schema(&self) -> Result<CsvSchema, CliError> {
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
            return Err(CliError::Args(
                "data_config の media / media_spend 列指定が整合していません".into(),
            ));
        }

        let mut channel_names: Vec<String> = channel_to_media.keys().cloned().collect();
        channel_names.sort();

        let mut media_channels = Vec::with_capacity(channel_names.len());
        for ch in channel_names {
            let media_column = channel_to_media[&ch].clone();
            let spend_column = channel_to_spend.get(&ch).cloned().ok_or_else(|| {
                CliError::Args(format!(
                    "チャネル '{ch}' に対応する media_spend 列が data_config にありません"
                ))
            })?;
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
                let frequency_column = ch_to_freq.get(&ch).cloned().ok_or_else(|| {
                    CliError::Args(format!(
                        "R&F チャネル '{ch}' に対応する frequency 列がありません"
                    ))
                })?;
                let spend_column = ch_to_spend.get(&ch).cloned().ok_or_else(|| {
                    CliError::Args(format!(
                        "R&F チャネル '{ch}' に対応する rf_spend 列がありません"
                    ))
                })?;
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
                return Err(CliError::Args(
                    "data_config の reach / frequency / rf_spend 列数が一致しません".into(),
                ));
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

/// `ModelSpec` JSON または `mmm-studio` の `resolved_config` JSON を読み込む。
fn load_model_spec(path: &Path) -> Result<ModelSpec, CliError> {
    let text =
        fs::read_to_string(path).map_err(|e| CliError::Io(format!("{}: {e}", path.display())))?;
    ModelSpec::from_json_str(&text).map_err(CliError::Args)
}

fn parse_flags(args: &[String]) -> Result<HashMap<String, String>, CliError> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let key = &args[i];
        if !key.starts_with("--") {
            return Err(CliError::Args(format!("不正な位置引数: {key}")));
        }
        let val = args
            .get(i + 1)
            .ok_or_else(|| CliError::Args(format!("オプション {key} に値が指定されていません")))?;
        map.insert(key.clone(), val.clone());
        i += 2;
    }
    Ok(map)
}

fn require_flag<'a>(flags: &'a HashMap<String, String>, key: &str) -> Result<&'a str, CliError> {
    flags
        .get(key)
        .map(|s| s.as_str())
        .ok_or_else(|| CliError::Args(format!("必須オプション {key} が指定されていません")))
}

fn parse_opt_usize(
    flags: &HashMap<String, String>,
    key: &str,
    default: usize,
) -> Result<usize, CliError> {
    match flags.get(key) {
        Some(v) => v
            .parse::<usize>()
            .map_err(|e| CliError::Args(format!("{key} の整数パース失敗: {e}"))),
        None => Ok(default),
    }
}

fn parse_opt_f64(flags: &HashMap<String, String>, key: &str) -> Result<Option<f64>, CliError> {
    match flags.get(key) {
        Some(v) => v
            .parse::<f64>()
            .map(Some)
            .map_err(|e| CliError::Args(format!("{key} の数値パース失敗: {e}"))),
        None => Ok(None),
    }
}

fn cmd_generate_sample(args: &[String]) -> Result<(), CliError> {
    let flags = parse_flags(args)?;
    let out_csv = require_flag(&flags, "--out-csv")?;
    let out_data_config = flags.get("--out-data-config").map(|s| s.as_str());
    let n_geos = parse_opt_usize(&flags, "--geos", 4)?;
    let n_times = parse_opt_usize(&flags, "--times", 40)?;
    let seed = parse_opt_usize(&flags, "--seed", 42)? as u64;

    let ds = generate_synthetic_dataset(SyntheticConfig {
        n_geos,
        n_times,
        seed,
        ..Default::default()
    })
    .map_err(|e| CliError::Runtime(e.to_string()))?;

    let inp = &ds.input;
    let mut csv = String::from("geo,time,kpi,population");
    for ch in &inp.media_channels {
        csv.push_str(&format!(",{ch}_imp,{ch}_spend"));
    }
    for ctrl in &inp.control_variables {
        csv.push_str(&format!(",{ctrl}"));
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
            csv.push('\n');
        }
    }
    fs::write(out_csv, csv).map_err(|e| CliError::Io(format!("{out_csv}: {e}")))?;

    if let Some(cfg_path) = out_data_config {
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
                reach: Vec::new(),
                frequency: Vec::new(),
                rf_spend: Vec::new(),
                organic_media: Vec::new(),
                non_media_treatments: Vec::new(),
            },
            media_to_channel,
            media_spend_to_channel,
            reach_to_channel: HashMap::new(),
            frequency_to_channel: HashMap::new(),
            rf_spend_to_channel: HashMap::new(),
        };
        let json = serde_json::to_string_pretty(&cfg).map_err(|e| CliError::Json(e.to_string()))?;
        fs::write(cfg_path, json).map_err(|e| CliError::Io(format!("{cfg_path}: {e}")))?;
    }

    Ok(())
}

fn cmd_fit(args: &[String]) -> Result<(), CliError> {
    let flags = parse_flags(args)?;
    let csv_path = require_flag(&flags, "--csv")?;
    let data_config_path = require_flag(&flags, "--data-config")?;
    let out_model = require_flag(&flags, "--out-model")?;

    let cfg_text = fs::read_to_string(data_config_path)
        .map_err(|e| CliError::Io(format!("{data_config_path}: {e}")))?;
    let data_cfg: DataConfigJson =
        serde_json::from_str(&cfg_text).map_err(|e| CliError::Json(e.to_string()))?;
    let schema = data_cfg.to_csv_schema()?;
    let input =
        load_csv_from_path(csv_path, &schema).map_err(|e| CliError::Runtime(e.to_string()))?;

    let spec = match flags.get("--spec") {
        Some(path) => load_model_spec(Path::new(path))?,
        None => ModelSpec::default(),
    };

    let sample_cfg = SampleConfig {
        n_chains: parse_opt_usize(&flags, "--chains", 4)?,
        n_warmup: parse_opt_usize(&flags, "--warmup", 300)?,
        n_draws: parse_opt_usize(&flags, "--draws", 300)?,
        max_tree_depth: parse_opt_usize(&flags, "--max-tree-depth", 10)? as u64,
        target_accept_prob: parse_opt_f64(&flags, "--target-accept")?.unwrap_or(0.85),
        seed: parse_opt_usize(&flags, "--seed", 42)? as u64,
    };

    let backend = CpuF64Backend::new(&input, spec.clone(), None)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let trace =
        sample_posterior(&backend, sample_cfg).map_err(|e| CliError::Runtime(e.to_string()))?;

    let fitted = FittedModel::new(input, spec, trace);
    fitted
        .save_json(out_model)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    Ok(())
}

fn cmd_analyze(args: &[String]) -> Result<(), CliError> {
    let flags = parse_flags(args)?;
    let model_path = require_flag(&flags, "--model")?;
    let marginal_step = parse_opt_f64(&flags, "--marginal-step")?.unwrap_or(0.01);

    let fitted =
        FittedModel::load_json(model_path).map_err(|e| CliError::Runtime(e.to_string()))?;
    let constrained = fitted
        .constrained_draws()
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let report = analyze_posterior(
        &fitted.input,
        &fitted.spec,
        &constrained,
        fitted.trace.total_divergences(),
        None,
        marginal_step,
    )
    .map_err(|e| CliError::Runtime(e.to_string()))?;

    if let Some(json_path) = flags.get("--out-json") {
        let json = report
            .to_json()
            .map_err(|e| CliError::Runtime(e.to_string()))?;
        fs::write(json_path, json).map_err(|e| CliError::Io(format!("{json_path}: {e}")))?;
    }
    if let Some(csv_path) = flags.get("--out-csv") {
        fs::write(csv_path, report.to_channel_metrics_csv())
            .map_err(|e| CliError::Io(format!("{csv_path}: {e}")))?;
    }
    if let Some(md_path) = flags.get("--out-md") {
        fs::write(md_path, report.to_markdown())
            .map_err(|e| CliError::Io(format!("{md_path}: {e}")))?;
    }
    if !flags.contains_key("--out-json")
        && !flags.contains_key("--out-csv")
        && !flags.contains_key("--out-md")
    {
        println!("{}", report.to_markdown());
    }
    Ok(())
}

fn cmd_optimize(args: &[String]) -> Result<(), CliError> {
    let flags = parse_flags(args)?;
    let model_path = require_flag(&flags, "--model")?;
    let step = parse_opt_f64(&flags, "--step")?.unwrap_or(0.02);
    let min_mult = parse_opt_f64(&flags, "--min-multiplier")?.unwrap_or(0.0);
    let max_mult = parse_opt_f64(&flags, "--max-multiplier")?.unwrap_or(2.0);
    let budget_bins = parse_opt_usize(&flags, "--budget-bins", 1000)?;

    let fitted =
        FittedModel::load_json(model_path).map_err(|e| CliError::Runtime(e.to_string()))?;
    let constrained = fitted
        .constrained_draws()
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let grid = ResponseGrid::build(
        &fitted.input,
        &fitted.spec,
        &constrained,
        None,
        GridConfig {
            min_multiplier: min_mult,
            max_multiplier: max_mult,
            multiplier_step: step,
            start_time_idx: 0,
            end_time_idx: None,
        },
    )
    .map_err(|e| CliError::Runtime(e.to_string()))?;

    let scenario = if let Some(b) = parse_opt_f64(&flags, "--fixed-budget")? {
        BudgetScenario::FixedBudget { total_budget: b }
    } else if let Some(roi) = parse_opt_f64(&flags, "--target-roi")? {
        BudgetScenario::FlexibleTargetRoi { min_roi: roi }
    } else if let Some(mroi) = parse_opt_f64(&flags, "--target-mroi")? {
        BudgetScenario::FlexibleTargetMroi { min_mroi: mroi }
    } else {
        BudgetScenario::FixedBudget {
            total_budget: grid.historical_total_spend(),
        }
    };

    let result = optimize_budget(&grid, scenario, budget_bins)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let json = serde_json::to_string_pretty(&result).map_err(|e| CliError::Json(e.to_string()))?;

    if let Some(out_json) = flags.get("--out-json") {
        fs::write(out_json, json).map_err(|e| CliError::Io(format!("{out_json}: {e}")))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn run_cli(args: &[String]) -> Result<(), CliError> {
    let Some(subcmd) = args.first().map(|s| s.as_str()) else {
        return Err(CliError::Args(
            "サブコマンドを指定してください: generate-sample | fit | analyze | optimize".into(),
        ));
    };
    let rest = &args[1..];
    match subcmd {
        "generate-sample" => cmd_generate_sample(rest),
        "fit" => cmd_fit(rest),
        "analyze" => cmd_analyze(rest),
        "optimize" => cmd_optimize(rest),
        "-h" | "--help" | "help" => {
            println!("Usage: rust-meridian <generate-sample|fit|analyze|optimize> [OPTIONS]");
            Ok(())
        }
        other => Err(CliError::Args(format!("未知のサブコマンド: {other}"))),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run_cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_end_to_end_generate_fit_analyze_optimize() {
        let tmp_dir = std::env::temp_dir().join("rust_meridian_cli_e2e_test");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let csv_path = tmp_dir.join("sample.csv");
        let cfg_path = tmp_dir.join("data_config.json");
        let spec_path = tmp_dir.join("resolved_config.json");
        let model_path = tmp_dir.join("fitted_model.json");
        let report_json = tmp_dir.join("report.json");
        let metrics_csv = tmp_dir.join("channel_metrics.csv");
        let opt_json = tmp_dir.join("optimization.json");

        // mmm-studio の resolved_config 形式の spec ファイルを用意
        fs::write(
            &spec_path,
            r#"{"model_spec_kwargs": {"max_lag": 4, "knots": 5, "media_effects_dist": "log_normal"}}"#,
        )
        .unwrap();

        let s = |p: &Path| p.to_string_lossy().to_string();

        // 1. generate-sample
        run_cli(&[
            "generate-sample".into(),
            "--out-csv".into(),
            s(&csv_path),
            "--out-data-config".into(),
            s(&cfg_path),
            "--geos".into(),
            "3".into(),
            "--times".into(),
            "24".into(),
        ])
        .expect("generate-sample");

        // 2. fit
        run_cli(&[
            "fit".into(),
            "--csv".into(),
            s(&csv_path),
            "--data-config".into(),
            s(&cfg_path),
            "--spec".into(),
            s(&spec_path),
            "--out-model".into(),
            s(&model_path),
            "--chains".into(),
            "2".into(),
            "--warmup".into(),
            "150".into(),
            "--draws".into(),
            "150".into(),
        ])
        .expect("fit");

        // 3. analyze
        run_cli(&[
            "analyze".into(),
            "--model".into(),
            s(&model_path),
            "--out-json".into(),
            s(&report_json),
            "--out-csv".into(),
            s(&metrics_csv),
        ])
        .expect("analyze");

        let csv_text = fs::read_to_string(&metrics_csv).unwrap();
        assert!(csv_text.starts_with(
            "channel,roi_mean,roi_ci_lo,roi_ci_hi,incremental_outcome_mean,pct_of_contribution_mean"
        ));
        assert!(csv_text.contains("channel_0"));

        // 4. optimize
        run_cli(&[
            "optimize".into(),
            "--model".into(),
            s(&model_path),
            "--step".into(),
            "0.1".into(),
            "--out-json".into(),
            s(&opt_json),
        ])
        .expect("optimize");

        let opt_text = fs::read_to_string(&opt_json).unwrap();
        assert!(opt_text.contains("\"optimal_total_outcome\""));

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
