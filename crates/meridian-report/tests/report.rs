use meridian_analysis::analyze_posterior;
use meridian_backend::CpuF64Backend;
use meridian_data::{
    SyntheticChannelParams, SyntheticConfig, SyntheticRfChannelParams, generate_synthetic_dataset,
};
use meridian_model::ModelSpec;
use meridian_report::{Context, model_report, render_model};
use meridian_sampler::{SampleConfig, sample_posterior};

/// 分解の合計が期待成果と、有料メディアの増分が `analyze_posterior` と一致し、
/// 期待成果が実績を再現すること。施策の種類ごとに計算の道が違うので、全種類を 1 つのモデルに入れる。
/// 名前に `</script>` を含むチャネルがあっても、埋め込んだデータが途中で切れないこと。
#[test]
fn decomposition_matches_analysis_and_survives_hostile_names() {
    let channel = |name: &str, alpha, beta| SyntheticChannelParams {
        name: name.into(),
        alpha,
        ec: 1.0,
        slope: 1.0,
        beta,
        unit_cost: 1.0,
    };
    let data = generate_synthetic_dataset(SyntheticConfig {
        n_geos: 3,
        n_times: 40,
        channels: vec![
            channel("</script><b>TV", 0.5, 0.6),
            channel("Search", 0.2, 0.4),
        ],
        rf_channels: vec![SyntheticRfChannelParams {
            name: "Video".into(),
            alpha: 0.3,
            ec: 1.0,
            slope: 1.0,
            beta: 0.3,
            unit_cost: 1.0,
        }],
        n_organic_media: 1,
        n_non_media_treatments: 1,
        ..Default::default()
    })
    .unwrap();
    let (input, spec) = (data.input, ModelSpec::default());
    let backend = CpuF64Backend::new(&input, spec.clone(), None).unwrap();
    let config = SampleConfig {
        n_chains: 2,
        n_warmup: 150,
        n_draws: 100,
        max_tree_depth: 8,
        target_accept_prob: 0.85,
        seed: 1,
    };
    let trace = sample_posterior(&backend, config).unwrap();
    let chains = meridian_analysis::FittedModel::new(input.clone(), spec.clone(), trace)
        .constrained_draws()
        .unwrap();
    let analysis = analyze_posterior(&input, &spec, &chains, 0, None, 0.01).unwrap();
    let context = Context {
        is_revenue: true,
        ..Default::default()
    };
    let report = model_report(&input, &spec, &chains, None, &analysis, context).unwrap();

    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * a.abs().max(1.0), "{a} != {b}");
    assert_eq!(report.contributors.len(), 5);
    for (c, m) in report.contributors.iter().zip(&analysis.channels) {
        close(c.incremental.mean, m.incremental_outcome.mean);
    }
    let baseline: f64 = report.weekly.baseline.iter().sum();
    let parts: f64 = report.contributors.iter().map(|c| c.incremental.mean).sum();
    close(baseline + parts, report.total.expected);
    assert!(report.fit[0].r2 > 0.9, "R² = {}", report.fit[0].r2);

    let html = render_model(&report);
    let start = html.find(r#"id="data">"#).unwrap() + r#"id="data">"#.len();
    let json = &html[start..start + html[start..].find("</script>").unwrap()];
    let data: serde_json::Value = serde_json::from_str(json).unwrap();
    assert_eq!(data["contributors"][0]["name"], "</script><b>TV");
}
