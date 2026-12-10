//! 収束診断（Split-R-hat / ESS）・ROI / mROI / 貢献度集計・応答グリッド予算最適化を担うクレート。

pub mod diagnostics;
pub mod metrics;
pub mod optimizer;
pub mod serde_model;

pub use diagnostics::{
    ModelDiagnostics, ParameterDiagnostics, SummaryStats, compute_split_rhat_and_ess,
    diagnose_posterior, quantile_sorted,
};
pub use metrics::{
    AnalysisReport, ChannelMetrics, analyze_posterior, compute_channel_incremental_outcome_for_draw,
};
pub use optimizer::{
    BudgetScenario, ChannelAllocation, ChannelResponseCurve, GridConfig, OptimizationResult,
    ResponseGrid, optimize_budget,
};
pub use serde_model::FittedModel;

use thiserror::Error;

/// 分析・最適化時のエラー。
#[derive(Debug, Error)]
pub enum AnalysisError {
    #[error("入力パラメータが不正です: {0}")]
    InvalidInput(String),

    #[error("シリアライズに失敗しました: {0}")]
    Serialization(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use meridian_backend::CpuF64Backend;
    use meridian_data::{SyntheticChannelParams, SyntheticConfig, generate_synthetic_dataset};
    use meridian_model::ModelSpec;
    use meridian_sampler::{SampleConfig, sample_posterior};

    #[test]
    fn split_rhat_detects_convergence_and_non_convergence() {
        // 収束している 4 チェーン（同一分布付近の独立サンプル）
        let converged: Vec<Vec<f64>> = (0..4)
            .map(|c| (0..200).map(|i| ((i * 7 + c * 13) as f64).sin()).collect())
            .collect();
        let (rhat_ok, ess_ok) = compute_split_rhat_and_ess(&converged);
        assert!(
            rhat_ok < 1.05,
            "expected converged R-hat < 1.05, got {rhat_ok}"
        );
        assert!(ess_ok > 100.0, "expected high ESS, got {ess_ok}");

        // 収束していない 2 チェーン（平均が大きく乖離）
        let diverged = vec![
            (0..200).map(|i| 0.0 + 0.1 * (i as f64).sin()).collect(),
            (0..200).map(|i| 10.0 + 0.1 * (i as f64).cos()).collect(),
        ];
        let (rhat_bad, ess_bad) = compute_split_rhat_and_ess(&diverged);
        assert!(
            rhat_bad > 2.0,
            "expected non-converged R-hat > 2.0, got {rhat_bad}"
        );
        assert!(
            ess_bad < 20.0,
            "expected low ESS for diverged chains, got {ess_bad}"
        );
    }

    #[test]
    fn end_to_end_analysis_report_and_roi_consistency() {
        let cfg = SyntheticConfig {
            n_geos: 3,
            n_times: 32,
            channels: vec![
                SyntheticChannelParams {
                    name: "tv".into(),
                    alpha: 0.4,
                    ec: 1.0,
                    slope: 1.0,
                    beta: 0.7,
                    unit_cost: 0.5,
                },
                SyntheticChannelParams {
                    name: "search".into(),
                    alpha: 0.6,
                    ec: 1.0,
                    slope: 1.0,
                    beta: 0.5,
                    unit_cost: 0.4,
                },
            ],
            n_controls: 1,
            max_lag: 4,
            noise_sigma: 0.04,
            seed: 99,
            ..Default::default()
        };
        let ds = generate_synthetic_dataset(cfg).unwrap();
        let spec = ModelSpec {
            max_lag: 4,
            n_knots: Some(5),
            ..Default::default()
        };
        let backend = CpuF64Backend::new(&ds.input, spec.clone(), None).unwrap();
        let trace = sample_posterior(
            &backend,
            SampleConfig {
                n_chains: 4,
                n_warmup: 250,
                n_draws: 250,
                max_tree_depth: 10,
                target_accept_prob: 0.85,
                seed: 11,
            },
        )
        .unwrap();
        let constrained = trace.constrained_draws(&backend).unwrap();

        let report = analyze_posterior(
            &ds.input,
            &spec,
            &constrained,
            trace.total_divergences(),
            None,
            0.01,
        )
        .unwrap();

        // 収束していること（R-hat < 1.1）
        assert!(
            report.diagnostics.is_converged(1.1),
            "expected converged model, max_r_hat={}",
            report.diagnostics.max_r_hat
        );

        // ROI 再パラメータ化の一貫性: 増分成果 / 総広告費 == パラメータ roi_m
        for (mi, ch) in report.channels.iter().enumerate() {
            let param_roi_mean = constrained
                .iter()
                .flatten()
                .map(|p| p.roi_m[mi])
                .sum::<f64>()
                / (constrained.len() * constrained[0].len()) as f64;
            assert!(
                (ch.roi.mean - param_roi_mean).abs() < 1e-10,
                "ROI mismatch for channel {mi}: {} vs {param_roi_mean}",
                ch.roi.mean
            );
            // 収穫逓減（Hill slope = 1.0）により、mROI は常に 0 < mROI < ROI を満たす
            assert!(
                ch.mroi.mean > 0.0 && ch.mroi.mean < ch.roi.mean,
                "expected 0 < mROI < ROI, got mROI={}, ROI={}",
                ch.mroi.mean,
                ch.roi.mean
            );
        }

        // JSON / Markdown 出力が生成できること
        let json = report.to_json().unwrap();
        assert!(json.contains("\"tv\""));
        let md = report.to_markdown();
        assert!(md.contains("# Meridian Analysis Report"));

        // TSK-010: 応答グリッド事前計算と固定・変動予算最適化の検証
        let grid = ResponseGrid::build(
            &ds.input,
            &spec,
            &constrained,
            None,
            GridConfig {
                min_multiplier: 0.0,
                max_multiplier: 2.0,
                multiplier_step: 0.05,
                start_time_idx: 0,
                end_time_idx: None,
            },
        )
        .unwrap();

        let hist_budget = grid.historical_total_spend();
        let hist_outcome = grid.historical_total_expected_outcome();

        // 1. 固定予算シナリオ: 現状と同額の予算で再配分すると期待増分成果が現状以上になる
        let fixed_res = optimize_budget(
            &grid,
            BudgetScenario::FixedBudget {
                total_budget: hist_budget,
            },
            1000,
        )
        .unwrap();
        assert!(fixed_res.optimal_total_spend <= hist_budget + 1e-6);
        assert!(
            fixed_res.optimal_total_outcome >= hist_outcome * 0.995,
            "fixed budget outcome {} < historical {}",
            fixed_res.optimal_total_outcome,
            hist_outcome
        );

        // 2. 変動予算（目標総 ROI 制約）: 指定 ROI 以上を満たしつつ成果最大化
        let target_roi = fixed_res.optimal_total_roi * 0.9;
        let flex_roi_res = optimize_budget(
            &grid,
            BudgetScenario::FlexibleTargetRoi {
                min_roi: target_roi,
            },
            1000,
        )
        .unwrap();
        assert!(
            flex_roi_res.optimal_total_roi >= target_roi - 1e-9,
            "ROI {} < target {target_roi}",
            flex_roi_res.optimal_total_roi
        );
        assert!(flex_roi_res.optimal_total_outcome >= fixed_res.optimal_total_outcome * 0.995);

        // 3. 変動予算（目標チャネル mROI 制約）: mROI 下限を高くすると最適総予算が減少する
        let mroi_low = optimize_budget(
            &grid,
            BudgetScenario::FlexibleTargetMroi { min_mroi: 0.1 },
            1000,
        )
        .unwrap();
        let mroi_high = optimize_budget(
            &grid,
            BudgetScenario::FlexibleTargetMroi { min_mroi: 2.0 },
            1000,
        )
        .unwrap();
        assert!(
            mroi_high.optimal_total_spend <= mroi_low.optimal_total_spend + 1e-9,
            "higher mROI floor should not increase spend: {} vs {}",
            mroi_high.optimal_total_spend,
            mroi_low.optimal_total_spend
        );
    }
}
