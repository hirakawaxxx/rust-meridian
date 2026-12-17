//! GPU（`WgpuF32Backend`）と CPU（`CpuF64Backend`）の対数事後確率・勾配の一致を確認する回帰テスト。
//!
//! GPU アダプタが見つからない環境（GPU のない CI など）ではスキップする。

use meridian_backend::{CpuF64Backend, LogPosteriorBackend};
use meridian_data::{SyntheticConfig, generate_synthetic_dataset};
use meridian_gpu::{GpuError, WgpuF32Backend};
use meridian_model::{MediaEffectsDist, ModelSpec};

/// f32 混合精度を考慮した許容誤差（|a| が 1 未満なら絶対誤差、それ以上なら相対誤差）。
const TOL: f64 = 1e-3;

fn check_gpu_matches_cpu(dist: MediaEffectsDist, n_geos: usize) {
    let ds = generate_synthetic_dataset(SyntheticConfig {
        n_geos,
        n_times: 52,
        n_controls: 1,
        max_lag: 4,
        seed: 7,
        ..Default::default()
    })
    .expect("synthetic");
    let spec = ModelSpec {
        max_lag: 4,
        n_knots: Some(6),
        media_effects_dist: dist,
        ..Default::default()
    };

    let gpu = match WgpuF32Backend::new(&ds.input, spec.clone()) {
        Ok(b) => b,
        Err(GpuError::NoAdapter) | Err(GpuError::DeviceRequest(_)) => {
            eprintln!("GPU アダプタがないためスキップします");
            return;
        }
        Err(e) => panic!("GPU backend: {e}"),
    };
    let cpu = CpuF64Backend::new(&ds.input, spec, None).expect("cpu backend");

    let dim = cpu.dim();
    let pos: Vec<f64> = (0..dim).map(|i| 0.3 * ((i as f64) * 0.7).sin()).collect();
    let mut grad_cpu = vec![0.0; dim];
    let mut grad_gpu = vec![0.0; dim];
    let lp_cpu = cpu.logp_and_grad(&pos, &mut grad_cpu).unwrap();
    let lp_gpu = gpu.logp_and_grad(&pos, &mut grad_gpu).unwrap();

    let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(1.0);
    assert!(
        rel(lp_cpu, lp_gpu) < TOL,
        "{dist:?} G={n_geos}: logp cpu={lp_cpu} gpu={lp_gpu}"
    );
    for (i, (a, b)) in grad_cpu.iter().zip(grad_gpu.iter()).enumerate() {
        assert!(
            rel(*a, *b) < TOL,
            "{dist:?} G={n_geos}: grad[{i}] cpu={a} gpu={b}"
        );
    }
}

#[test]
fn gpu_grad_matches_cpu_lognormal_multi_geo() {
    check_gpu_matches_cpu(MediaEffectsDist::LogNormal, 5);
}

#[test]
fn gpu_grad_matches_cpu_normal_multi_geo() {
    check_gpu_matches_cpu(MediaEffectsDist::Normal, 5);
}

#[test]
fn gpu_grad_matches_cpu_normal_single_geo() {
    check_gpu_matches_cpu(MediaEffectsDist::Normal, 1);
}
