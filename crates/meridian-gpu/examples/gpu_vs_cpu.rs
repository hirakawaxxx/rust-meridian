//! Metal / Vulkan GPU（`wgpu` `f32` 混合精度）と CPU `f64` の精度・速度比較ベンチマーク。

use std::time::Instant;

use meridian_analysis::{GridConfig, ResponseGrid};
use meridian_backend::{CpuF64Backend, LogPosteriorBackend};
use meridian_data::{SyntheticConfig, generate_synthetic_dataset};
use meridian_gpu::{WgpuF32Backend, gpu_build_response_grid};
use meridian_model::ModelSpec;
use meridian_sampler::{SampleConfig, sample_posterior, sample_prior};

fn main() {
    let cfg = SyntheticConfig {
        n_geos: 10,
        n_times: 104,
        n_controls: 1,
        max_lag: 4,
        seed: 42,
        ..Default::default()
    };
    let ds = generate_synthetic_dataset(cfg).expect("synthetic");
    let spec = ModelSpec {
        max_lag: 4,
        n_knots: Some(12),
        ..Default::default()
    };

    let cpu_backend = CpuF64Backend::new(&ds.input, spec.clone(), None).expect("cpu backend");
    let gpu_backend = WgpuF32Backend::new(&ds.input, spec.clone()).expect("gpu backend");
    let info = gpu_backend.device_info();
    println!(
        "=== GPU Device: {} (Backend: {}, Type: {}) ===",
        info.name, info.backend, info.device_type
    );

    // 1. 対数事後確率と勾配の 1 点精度および 500 回評価レイテンシ比較
    let dim = cpu_backend.dim();
    let pos: Vec<f64> = (0..dim).map(|i| 0.1 * ((i as f64) * 0.7).sin()).collect();
    let mut grad_cpu = vec![0.0; dim];
    let mut grad_gpu = vec![0.0; dim];
    let lp_cpu = cpu_backend.logp_and_grad(&pos, &mut grad_cpu).unwrap();
    let lp_gpu = gpu_backend.logp_and_grad(&pos, &mut grad_gpu).unwrap();
    let lp_rel_err = (lp_cpu - lp_gpu).abs() / lp_cpu.abs().max(1.0);
    let max_grad_rel_err = grad_cpu
        .iter()
        .zip(grad_gpu.iter())
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0f64, f64::max);

    let n_eval = 500usize;
    let t_eval_cpu = Instant::now();
    for _ in 0..n_eval {
        let _ = cpu_backend.logp_and_grad(&pos, &mut grad_cpu).unwrap();
    }
    let cpu_us_per_eval = t_eval_cpu.elapsed().as_secs_f64() * 1e6 / (n_eval as f64);

    let t_eval_gpu = Instant::now();
    for _ in 0..n_eval {
        let _ = gpu_backend.logp_and_grad(&pos, &mut grad_gpu).unwrap();
    }
    let gpu_us_per_eval = t_eval_gpu.elapsed().as_secs_f64() * 1e6 / (n_eval as f64);

    println!(
        "\n[1] Log-Posterior & Gradient Accuracy & Single-Eval Latency (10 geos x 104w, dim={dim})"
    );
    println!("  logp_cpu={lp_cpu:.6}, logp_gpu={lp_gpu:.6}, rel_err={lp_rel_err:.2e}");
    println!("  max_grad_rel_err={max_grad_rel_err:.2e}");
    println!(
        "  latency: CPU f64={cpu_us_per_eval:.1} us/eval vs GPU f32={gpu_us_per_eval:.1} us/eval ({:.1}x slower due to per-step GPU sync)",
        gpu_us_per_eval / cpu_us_per_eval
    );

    // 2. NUTS 推論（CPU f64 vs Metal GPU f32 混合精度）: 2 チェーン × (50 + 50)
    let sample_cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: 50,
        max_tree_depth: 8,
        target_accept_prob: 0.85,
        seed: 42,
    };
    let t0 = Instant::now();
    let trace_cpu = sample_posterior(&cpu_backend, sample_cfg).expect("cpu nuts");
    let cpu_nuts_sec = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let trace_gpu = sample_posterior(&gpu_backend, sample_cfg).expect("gpu nuts");
    let gpu_nuts_sec = t1.elapsed().as_secs_f64();

    let draws_cpu = trace_cpu.constrained_draws(&cpu_backend).unwrap();
    let draws_gpu = trace_gpu.constrained_draws(gpu_backend.cpu_ref()).unwrap();
    println!("\n[2] NUTS Posterior Sampling Sanity & Speed (2 chains x (50+50))");
    println!(
        "  CPU f64        : {cpu_nuts_sec:.2}s (divergences={})",
        trace_cpu.total_divergences()
    );
    println!(
        "  GPU f32 mixed  : {gpu_nuts_sec:.2}s (divergences={})",
        trace_gpu.total_divergences()
    );
    for mi in 0..ds.input.n_media_channels() {
        let mean_cpu: f64 = draws_cpu.iter().flatten().map(|p| p.roi_m[mi]).sum::<f64>()
            / (draws_cpu.len() * draws_cpu[0].len()) as f64;
        let mean_gpu: f64 = draws_gpu.iter().flatten().map(|p| p.roi_m[mi]).sum::<f64>()
            / (draws_gpu.len() * draws_gpu[0].len()) as f64;
        println!(
            "  ROI[ch_{mi}]     : cpu={mean_cpu:.4}, gpu={mean_gpu:.4}, diff={:.4}",
            (mean_cpu - mean_gpu).abs()
        );
    }

    // 3. 大規模応答グリッド計算（25 geos x 104w, 2,000 draws × 201 multipliers = 402,000 GPU threads/channel）
    let large_cfg = SyntheticConfig {
        n_geos: 25,
        n_times: 104,
        n_controls: 1,
        max_lag: 4,
        seed: 42,
        ..Default::default()
    };
    let large_ds = generate_synthetic_dataset(large_cfg).expect("large synthetic");
    let large_spec = ModelSpec {
        max_lag: 4,
        n_knots: Some(20),
        ..Default::default()
    };
    let large_cpu_backend = CpuF64Backend::new(&large_ds.input, large_spec.clone(), None).unwrap();
    let large_draws = vec![sample_prior(&large_cpu_backend, 2000, 42).unwrap()];

    let grid_cfg = GridConfig {
        min_multiplier: 0.0,
        max_multiplier: 2.0,
        multiplier_step: 0.01,
        start_time_idx: 0,
        end_time_idx: None,
    };
    let t2 = Instant::now();
    let grid_cpu =
        ResponseGrid::build(&large_ds.input, &large_spec, &large_draws, None, grid_cfg).unwrap();
    let cpu_grid_sec = t2.elapsed().as_secs_f64();

    let t3 = Instant::now();
    let grid_gpu =
        gpu_build_response_grid(&large_ds.input, &large_spec, &large_draws, grid_cfg).unwrap();
    let gpu_grid_sec = t3.elapsed().as_secs_f64();

    let max_grid_rel_err = grid_cpu
        .channels
        .iter()
        .zip(grid_gpu.channels.iter())
        .flat_map(|(c, g)| c.expected_outcomes.iter().zip(g.expected_outcomes.iter()))
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0f64, f64::max);

    println!(
        "\n[3] Large Response Grid Precomputation (2,000 draws x 201 multipliers x 25 geos x 104w)"
    );
    println!("  CPU f64 (rayon): {cpu_grid_sec:.3}s");
    println!(
        "  GPU f32 (Metal): {gpu_grid_sec:.3}s (speedup: {:.2}x)",
        cpu_grid_sec / gpu_grid_sec.max(1e-6)
    );
    println!("  max_grid_rel_err={max_grid_rel_err:.2e}");
}
