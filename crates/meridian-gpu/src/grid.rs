//! `wgpu`（Metal / Vulkan）による応答グリッド事前計算の GPU 並列実装。
//!
//! 1 チャネルあたり `n_draws × n_multipliers`（数万〜数十万スレッド）を 1 回の
//! コンピュートディスパッチで一括評価し、CPU `f64` で平均集約する。

use bytemuck::{Pod, Zeroable};
use meridian_analysis::{ChannelResponseCurve, GridConfig, ResponseGrid};
use meridian_backend::ConstrainedParams;
use meridian_data::{InputData, ScaledInputData};
use meridian_model::{ModelSpec, adstock_weights_into};
use wgpu::util::DeviceExt;

use crate::GpuError;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridUniforms {
    n_draws: u32,
    n_mult: u32,
    n_geos: u32,
    n_times: u32,
    n_media_times: u32,
    max_lag: u32,
    start_t: u32,
    end_t: u32,
}

const RESPONSE_GRID_WGSL: &str = r#"
struct Uniforms {
    n_draws: u32,
    n_mult: u32,
    n_geos: u32,
    n_times: u32,
    n_media_times: u32,
    max_lag: u32,
    start_t: u32,
    end_t: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> media_x: array<f32>;        // [G * T_m]
@group(0) @binding(2) var<storage, read> rev_scale: array<f32>;      // [G * T]
@group(0) @binding(3) var<storage, read> draw_weights: array<f32>;   // [D * (L+1)]
@group(0) @binding(4) var<storage, read> draw_ec_slope: array<vec2<f32>>; // [D]
@group(0) @binding(5) var<storage, read> draw_betas: array<f32>;     // [D * G]
@group(0) @binding(6) var<storage, read> multipliers: array<f32>;    // [K]
@group(0) @binding(7) var<storage, read_write> out_outcomes: array<f32>; // [D * K]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.n_draws * u.n_mult;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let d = idx / u.n_mult;
    let k = idx - d * u.n_mult;
    let mult = multipliers[k];
    if (mult <= 0.0) {
        out_outcomes[idx] = 0.0;
        return;
    }

    let lag_len = u.max_lag + 1u;
    let lag_offset = u.n_media_times - u.n_times;
    let w_base = d * lag_len;
    let b_base = d * u.n_geos;
    let ec_sl = draw_ec_slope[d];
    let ec = ec_sl.x;
    let slope = ec_sl.y;
    let is_unit_slope = abs(slope - 1.0) < 1e-6;

    var acc_out: f32 = 0.0;
    for (var gi: u32 = 0u; gi < u.n_geos; gi = gi + 1u) {
        let beta = draw_betas[b_base + gi];
        let x_base = gi * u.n_media_times;
        let r_base = gi * u.n_times;
        for (var ti: u32 = u.start_t; ti < u.end_t; ti = ti + 1u) {
            let src_t = lag_offset + ti;
            let max_s = min(u.max_lag, src_t);
            var ad: f32 = 0.0;
            for (var s: u32 = 0u; s <= max_s; s = s + 1u) {
                ad = ad + draw_weights[w_base + s] * media_x[x_base + (src_t - s)];
            }
            let q = ad * mult;
            if (q > 0.0) {
                var h: f32;
                if (is_unit_slope) {
                    h = q / (q + ec);
                } else {
                    h = 1.0 / (1.0 + exp(-slope * log(q / ec)));
                }
                acc_out = acc_out + beta * rev_scale[r_base + ti] * h;
            }
        }
    }
    out_outcomes[idx] = acc_out;
}
"#;

/// GPU（Metal / Vulkan）コンピュートシェーダーで `ResponseGrid` を一括並列計算する。
pub fn gpu_build_response_grid(
    input: &InputData,
    spec: &ModelSpec,
    constrained_chains: &[Vec<ConstrainedParams>],
    config: GridConfig,
) -> Result<ResponseGrid, GpuError> {
    if spec.hill_before_adstock {
        return Err(GpuError::InvalidInput(
            "gpu_build_response_grid は hill_before_adstock=false のみ対応しています".into(),
        ));
    }

    let scaled = ScaledInputData::from_input(input, None)
        .map_err(|e| GpuError::InvalidInput(e.to_string()))?;
    let g = input.n_geos();
    let t = input.n_times();
    let tm = input.n_media_times();
    let m = input.n_media_channels();
    let start_t = config.start_time_idx;
    let end_t = config.end_time_idx.unwrap_or(t).min(t);

    let all_draws: Vec<&ConstrainedParams> = constrained_chains.iter().flatten().collect();
    let d = all_draws.len();
    if d == 0 {
        return Err(GpuError::InvalidInput("事後サンプルが空です".into()));
    }

    let mut multipliers = Vec::new();
    let mut mult = config.min_multiplier;
    while mult <= config.max_multiplier + 1e-12 {
        multipliers.push(mult.min(config.max_multiplier));
        mult += config.multiplier_step;
    }
    let k_len = multipliers.len();
    let multipliers_f32: Vec<f32> = multipliers.iter().map(|&v| v as f32).collect();

    let s_y = scaled.kpi_transformer.std;
    let mut rev_scale_f32 = vec![0.0f32; g * t];
    for gi in 0..g {
        let pop_sy = input.population[gi] * s_y;
        for ti in 0..t {
            let rpk = match &input.revenue_per_kpi {
                Some(arr) => arr.get(gi, ti),
                None => 1.0,
            };
            rev_scale_f32[gi * t + ti] = (rpk * pop_sy) as f32;
        }
    }

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|_| GpuError::NoAdapter)?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("meridian-gpu-grid-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("response-grid-shader"),
        source: wgpu::ShaderSource::Wgsl(RESPONSE_GRID_WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("response-grid-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let uniforms = GridUniforms {
        n_draws: d as u32,
        n_mult: k_len as u32,
        n_geos: g as u32,
        n_times: t as u32,
        n_media_times: tm as u32,
        max_lag: spec.max_lag as u32,
        start_t: start_t as u32,
        end_t: end_t as u32,
    };
    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grid_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let rev_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("rev_scale"),
        contents: bytemuck::cast_slice(&rev_scale_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mult_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("multipliers"),
        contents: bytemuck::cast_slice(&multipliers_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let total_elems = d * k_len;
    let out_bytes = (total_elems * std::mem::size_of::<f32>()) as u64;
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out_outcomes"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging_outcomes"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let lag_len = spec.max_lag + 1;
    let mut w_tmp = vec![0.0f64; lag_len];
    let mut channels = Vec::with_capacity(m);

    for mi in 0..m {
        let mut media_x_f32 = vec![0.0f32; g * tm];
        let mut hist_spend = 0.0;
        for gi in 0..g {
            for ti in 0..tm {
                media_x_f32[gi * tm + ti] = scaled.media_scaled.get(gi, ti, mi) as f32;
            }
            for ti in start_t..end_t {
                hist_spend += input.media_spend.get(gi, ti, mi);
            }
        }

        let mut draw_weights_f32 = vec![0.0f32; d * lag_len];
        let mut draw_ec_slope_f32 = vec![0.0f32; d * 2];
        let mut draw_betas_f32 = vec![0.0f32; d * g];
        for (di, params) in all_draws.iter().enumerate() {
            adstock_weights_into(
                params.alpha_m[mi],
                spec.max_lag,
                spec.adstock_decay_type,
                &mut w_tmp,
            );
            for s in 0..lag_len {
                draw_weights_f32[di * lag_len + s] = w_tmp[s] as f32;
            }
            draw_ec_slope_f32[di * 2] = params.ec_m[mi] as f32;
            draw_ec_slope_f32[di * 2 + 1] = params.slope_m[mi] as f32;
            for gi in 0..g {
                draw_betas_f32[di * g + gi] = params.beta_gm[gi * m + mi] as f32;
            }
        }

        let media_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("media_x"),
            contents: bytemuck::cast_slice(&media_x_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("draw_weights"),
            contents: bytemuck::cast_slice(&draw_weights_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ec_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("draw_ec_slope"),
            contents: bytemuck::cast_slice(&draw_ec_slope_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let beta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("draw_betas"),
            contents: bytemuck::cast_slice(&draw_betas_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grid-bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: media_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ec_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: beta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mult_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("grid-enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("grid-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (total_elems as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_bytes);
        queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| GpuError::BufferMap(e.to_string()))?
            .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        let raw: &[f32] = bytemuck::cast_slice(&data);

        // CPU f64 でドロー平均を集約（桁落ち防止）
        let mut sums = vec![0.0f64; k_len];
        for di in 0..d {
            let row = &raw[di * k_len..(di + 1) * k_len];
            for k in 0..k_len {
                sums[k] += row[k] as f64;
            }
        }
        drop(data);
        staging_buf.unmap();

        let expected_outcomes: Vec<f64> = sums.iter().map(|&s| s / (d as f64)).collect();
        let spends: Vec<f64> = multipliers.iter().map(|&x| hist_spend * x).collect();
        // historical (multiplier == 1.0 に最も近い点)
        let hist_idx = multipliers
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - 1.0).abs().total_cmp(&(*b - 1.0).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);

        channels.push(ChannelResponseCurve {
            channel_name: input.media_channels[mi].clone(),
            historical_spend: hist_spend,
            historical_expected_outcome: expected_outcomes[hist_idx],
            multipliers: multipliers.clone(),
            spends,
            expected_outcomes,
        });
    }

    Ok(ResponseGrid { config, channels })
}
