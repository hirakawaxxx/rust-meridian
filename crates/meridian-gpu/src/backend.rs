//! `wgpu`（Metal / Vulkan）を用いた混合精度 `LogPosteriorBackend` 実装（`WgpuF32Backend`）。
//!
//! 重いメディア変換（アドストック畳み込み + ヒル飽和 + 偏微分）を GPU 上の `f32` WGSL
//! コンピュートシェーダーで並列実行し、ROI 再パラメータ化・対数尤度集約・NUTS 積分を
//! CPU `f64` で行う混合精度（Mixed Precision）構成。

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use meridian_backend::{
    BackendError, CpuF64Backend, LogPosteriorBackend, bijector::eval_prior_unconstrained,
};
use meridian_data::{InputData, ScaledInputData};
use meridian_model::{
    Distribution, KnotBasis, MediaEffectsDist, ModelSpec, adstock_weights_and_grad_into,
};
use wgpu::util::DeviceExt;

use crate::GpuError;

/// 使用中の GPU アダプタ情報。
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

type GpuMediaOutputs = (Vec<f32>, Vec<f32>, Vec<f32>);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MediaUniforms {
    n_media: u32,
    n_geos: u32,
    n_times: u32,
    n_media_times: u32,
    max_lag: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const MEDIA_TRANSFORM_WGSL: &str = r#"
struct Uniforms {
    n_media: u32,
    n_geos: u32,
    n_times: u32,
    n_media_times: u32,
    max_lag: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> media_x: array<f32>;     // [M * G * T_m]
@group(0) @binding(2) var<storage, read> weights: array<f32>;     // [M * (L+1)]
@group(0) @binding(3) var<storage, read> dweights: array<f32>;    // [M * (L+1)]
@group(0) @binding(4) var<storage, read> ec_slope: array<vec2<f32>>; // [M] -> (ec, slope)
@group(0) @binding(5) var<storage, read_write> out_val: array<f32>;  // [M * G * T]
@group(0) @binding(6) var<storage, read_write> out_da: array<f32>;   // [M * G * T]
@group(0) @binding(7) var<storage, read_write> out_dec: array<f32>;  // [M * G * T]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.n_media * u.n_geos * u.n_times;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let gt = u.n_geos * u.n_times;
    let mi = idx / gt;
    let rem = idx - mi * gt;
    let gi = rem / u.n_times;
    let ti = rem - gi * u.n_times;

    let lag_len = u.max_lag + 1u;
    let lag_offset = u.n_media_times - u.n_times;
    let src_t = lag_offset + ti;
    let max_s = min(u.max_lag, src_t);

    let x_base = (mi * u.n_geos + gi) * u.n_media_times;
    let w_base = mi * lag_len;

    var acc: f32 = 0.0;
    var dacc: f32 = 0.0;
    for (var s: u32 = 0u; s <= max_s; s = s + 1u) {
        let xv = media_x[x_base + (src_t - s)];
        acc = acc + weights[w_base + s] * xv;
        dacc = dacc + dweights[w_base + s] * xv;
    }

    let params = ec_slope[mi];
    let ec = params.x;
    let slope = params.y;

    if (acc <= 0.0) {
        out_val[idx] = 0.0;
        out_da[idx] = 0.0;
        out_dec[idx] = 0.0;
        return;
    }

    if (abs(slope - 1.0) < 1e-6) {
        let denom = acc + ec;
        let inv_d = 1.0 / denom;
        let inv_d2 = inv_d * inv_d;
        out_val[idx] = acc * inv_d;
        out_da[idx] = (ec * inv_d2) * dacc;
        out_dec[idx] = -acc * inv_d2;
    } else {
        let log_ratio = log(acc / ec);
        let h = 1.0 / (1.0 + exp(-slope * log_ratio));
        let h1m = h * (1.0 - h);
        out_val[idx] = h;
        out_da[idx] = (h1m * slope / acc) * dacc;
        out_dec[idx] = -h1m * slope / ec;
    }
}
"#;

struct GpuComputeState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    weights_buf: wgpu::Buffer,
    dweights_buf: wgpu::Buffer,
    ec_slope_buf: wgpu::Buffer,
    out_val_buf: wgpu::Buffer,
    out_da_buf: wgpu::Buffer,
    out_dec_buf: wgpu::Buffer,
    staging_val: wgpu::Buffer,
    staging_da: wgpu::Buffer,
    staging_dec: wgpu::Buffer,
    total_elems: usize,
}

/// `wgpu`（Metal / Vulkan）を使った混合精度（GPU `f32` + CPU `f64`）バックエンド。
pub struct WgpuF32Backend {
    info: GpuDeviceInfo,
    spec: ModelSpec,
    knot_basis: KnotBasis,
    cpu_ref: CpuF64Backend,
    kpi_scaled: Vec<f64>,
    controls_scaled: Vec<f64>,
    revenue_scale_gt: Vec<f64>,
    total_cost_m: Vec<f64>,
    gpu: Mutex<GpuComputeState>,
}

impl WgpuF32Backend {
    /// GPU アダプタ（macOS では Metal、Linux/Windows では Vulkan）を初期化してバックエンドを構築する。
    pub fn new(input: &InputData, spec: ModelSpec) -> Result<Self, GpuError> {
        if spec.hill_before_adstock {
            return Err(GpuError::InvalidInput(
                "WgpuF32Backend は現在 hill_before_adstock=false のみ対応しています".into(),
            ));
        }
        if input.n_rf_channels() > 0
            || input.n_organic_media_channels() > 0
            || input.n_non_media_treatments() > 0
        {
            return Err(GpuError::InvalidInput(
                "WgpuF32Backend は現在 R&F・Organic Media・Non-Media 施策に未対応です（CpuF64Backend を使用してください）".into(),
            ));
        }
        if spec.baseline_geo.is_some_and(|b| b != 0) {
            return Err(GpuError::InvalidInput(
                "WgpuF32Backend は現在 baseline_geo=0 のみ対応しています".into(),
            ));
        }
        if spec.media_prior_type != meridian_model::PriorType::Roi {
            return Err(GpuError::InvalidInput(
                "WgpuF32Backend は現在 media_prior_type=Roi のみ対応しています".into(),
            ));
        }
        if spec.holdout_mask.is_some() {
            return Err(GpuError::InvalidInput(
                "WgpuF32Backend は現在 holdout_mask に未対応です".into(),
            ));
        }
        let cpu_ref = CpuF64Backend::new(input, spec.clone(), None)
            .map_err(|e| GpuError::InvalidInput(e.to_string()))?;
        let scaled = ScaledInputData::from_input(input, None)
            .map_err(|e| GpuError::InvalidInput(e.to_string()))?;

        let g = input.n_geos();
        let t = input.n_times();
        let tm = input.n_media_times();
        let m = input.n_media_channels();
        let max_lag = spec.max_lag;
        let total_elems = (m * g * t).max(1);

        let knot_basis = if let Some(ref pos) = spec.knot_positions {
            KnotBasis::from_positions(t, pos.iter().map(|&p| p as f64).collect())
        } else {
            match spec.n_knots {
                Some(k) => KnotBasis::from_n_knots(t, k),
                None => KnotBasis::default_for(g, t),
            }
        };

        // media_x を [M * G * T_m] の f32 配列へ展開
        let mut media_x_f32 = vec![0.0f32; (m * g * tm).max(1)];
        for mi in 0..m {
            for gi in 0..g {
                for ti in 0..tm {
                    media_x_f32[(mi * g + gi) * tm + ti] =
                        scaled.media_scaled.get(gi, ti, mi) as f32;
                }
            }
        }

        let s_y = scaled.kpi_transformer.std;
        let mut revenue_scale_gt = vec![0.0; g * t];
        for gi in 0..g {
            let pop_sy = input.population[gi] * s_y;
            for ti in 0..t {
                let rpk = match &input.revenue_per_kpi {
                    Some(arr) => arr.get(gi, ti),
                    None => 1.0,
                };
                revenue_scale_gt[gi * t + ti] = rpk * pop_sy;
            }
        }

        let mut total_cost_m = vec![0.0; m];
        for mi in 0..m {
            let mut sum = 0.0;
            for gi in 0..g {
                for ti in 0..t {
                    sum += input.media_spend.get(gi, ti, mi);
                }
            }
            total_cost_m[mi] = sum;
        }

        let controls_scaled = match &scaled.controls_scaled {
            Some(arr) => arr.as_slice().to_vec(),
            None => Vec::new(),
        };

        // wgpu デバイス初期化
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|_| GpuError::NoAdapter)?;

        let adapter_info = adapter.get_info();
        let info = GpuDeviceInfo {
            name: adapter_info.name.clone(),
            backend: format!("{:?}", adapter_info.backend),
            device_type: format!("{:?}", adapter_info.device_type),
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("meridian-gpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("media-transform-shader"),
            source: wgpu::ShaderSource::Wgsl(MEDIA_TRANSFORM_WGSL.into()),
        });

        let uniforms = MediaUniforms {
            n_media: m as u32,
            n_geos: g as u32,
            n_times: t as u32,
            n_media_times: tm as u32,
            max_lag: max_lag as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let media_x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("media_x"),
            contents: bytemuck::cast_slice(&media_x_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let w_bytes = ((m * (max_lag + 1)).max(1) * std::mem::size_of::<f32>()) as u64;
        let weights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("weights"),
            size: w_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dweights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dweights"),
            size: w_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ec_slope_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ec_slope"),
            size: (m.max(1) * 2 * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let out_bytes = (total_elems * std::mem::size_of::<f32>()) as u64;
        let mk_out = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mk_staging = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let out_val_buf = mk_out("out_val");
        let out_da_buf = mk_out("out_da");
        let out_dec_buf = mk_out("out_dec");
        let staging_val = mk_staging("staging_val");
        let staging_da = mk_staging("staging_da");
        let staging_dec = mk_staging("staging_dec");

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("media-transform-pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("media-transform-bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: media_x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dweights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ec_slope_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_val_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_da_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_dec_buf.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            info,
            spec,
            knot_basis,
            cpu_ref,
            kpi_scaled: scaled.kpi_scaled.as_slice().to_vec(),
            controls_scaled,
            revenue_scale_gt,
            total_cost_m,
            gpu: Mutex::new(GpuComputeState {
                device,
                queue,
                pipeline,
                bind_group,
                weights_buf,
                dweights_buf,
                ec_slope_buf,
                out_val_buf,
                out_da_buf,
                out_dec_buf,
                staging_val,
                staging_da,
                staging_dec,
                total_elems,
            }),
        })
    }

    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.info
    }

    pub fn cpu_ref(&self) -> &CpuF64Backend {
        &self.cpu_ref
    }

    fn run_gpu_media_transform(
        &self,
        weights_f32: &[f32],
        dweights_f32: &[f32],
        ec_slope_f32: &[f32],
    ) -> Result<GpuMediaOutputs, BackendError> {
        let st = self
            .gpu
            .lock()
            .map_err(|_| BackendError::NumericalError("GPU mutex poisoned".into()))?;

        st.queue
            .write_buffer(&st.weights_buf, 0, bytemuck::cast_slice(weights_f32));
        st.queue
            .write_buffer(&st.dweights_buf, 0, bytemuck::cast_slice(dweights_f32));
        st.queue
            .write_buffer(&st.ec_slope_buf, 0, bytemuck::cast_slice(ec_slope_f32));

        let mut encoder = st
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("media-transform-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("media-transform-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&st.pipeline);
            pass.set_bind_group(0, &st.bind_group, &[]);
            let groups = (st.total_elems as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        let out_bytes = (st.total_elems * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(&st.out_val_buf, 0, &st.staging_val, 0, out_bytes);
        encoder.copy_buffer_to_buffer(&st.out_da_buf, 0, &st.staging_da, 0, out_bytes);
        encoder.copy_buffer_to_buffer(&st.out_dec_buf, 0, &st.staging_dec, 0, out_bytes);
        st.queue.submit(Some(encoder.finish()));

        let read_buf = |buf: &wgpu::Buffer| -> Result<Vec<f32>, BackendError> {
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = st.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| BackendError::NumericalError(e.to_string()))?
                .map_err(|e| BackendError::NumericalError(e.to_string()))?;
            let data = slice
                .get_mapped_range()
                .map_err(|e| BackendError::NumericalError(e.to_string()))?;
            let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
            drop(data);
            buf.unmap();
            Ok(out)
        };

        let vals = read_buf(&st.staging_val)?;
        let da = read_buf(&st.staging_da)?;
        let dec = read_buf(&st.staging_dec)?;
        Ok((vals, da, dec))
    }
}

impl LogPosteriorBackend for WgpuF32Backend {
    fn dim(&self) -> usize {
        self.cpu_ref.dim()
    }

    fn logp_and_grad(&self, position: &[f64], grad: &mut [f64]) -> Result<f64, BackendError> {
        let l = self.cpu_ref.layout();
        if position.len() != l.total_dim || grad.len() != l.total_dim {
            return Err(BackendError::DimensionMismatch {
                expected: l.total_dim,
                actual: position.len().min(grad.len()),
            });
        }
        grad.fill(0.0);

        let g = l.n_geos;
        let t = l.n_times;
        let m = l.n_media;
        let c = l.n_controls;
        let prior = &self.spec.prior;
        let std_normal = Distribution::Normal {
            loc: 0.0,
            scale: 1.0,
        };
        let mut logp = 0.0;

        // 1. 事前分布評価（CPU f64）
        let mut tau_g = vec![0.0; g];
        let mut tau_dx = vec![0.0; g];
        for idx in 0..g.saturating_sub(1) {
            let p_idx = l.tau_g_excl_baseline.start + idx;
            let ev = eval_prior_unconstrained(position[p_idx], prior.tau_g_excl_baseline);
            tau_g[idx + 1] = ev.value;
            tau_dx[idx + 1] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;
        }

        let mut knot_vals = vec![0.0; l.n_knots];
        let mut knot_dx = vec![0.0; l.n_knots];
        for k in 0..l.n_knots {
            let p_idx = l.knot_values.start + k;
            let ev = eval_prior_unconstrained(position[p_idx], prior.knot_values);
            knot_vals[k] = ev.value;
            knot_dx[k] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;
        }

        let mut gamma_c = vec![0.0; c];
        let mut gamma_dx = vec![0.0; c];
        let mut xi_c = vec![0.0; c];
        let mut xi_c_dx = vec![0.0; c];
        for ci in 0..c {
            let p_idx = l.gamma_c.start + ci;
            let ev = eval_prior_unconstrained(position[p_idx], prior.gamma_c);
            gamma_c[ci] = ev.value;
            gamma_dx[ci] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;

            if g > 1 {
                let x_idx = l.xi_c.start + ci;
                let ev_x = eval_prior_unconstrained(position[x_idx], prior.xi_c);
                xi_c[ci] = ev_x.value;
                xi_c_dx[ci] = ev_x.dx_du;
                logp += ev_x.logp_plus_logjac;
                grad[x_idx] += ev_x.d_logp_du;
            }
        }
        let mut gamma_gc = vec![0.0; g * c];
        if c > 0 {
            for gi in 0..g {
                for ci in 0..c {
                    if g > 1 {
                        let z_idx = l.z_gc.start + gi * c + ci;
                        let z = position[z_idx];
                        let ev_z = eval_prior_unconstrained(z, std_normal);
                        logp += ev_z.logp_plus_logjac;
                        grad[z_idx] += ev_z.d_logp_du;
                        gamma_gc[gi * c + ci] = gamma_c[ci] + xi_c[ci] * z;
                    } else {
                        gamma_gc[gi * c + ci] = gamma_c[ci];
                    }
                }
            }
        }

        let sigma_len = l.sigma.len();
        let mut sigma_vals = vec![0.0; sigma_len];
        let mut sigma_dx = vec![0.0; sigma_len];
        for si in 0..sigma_len {
            let p_idx = l.sigma.start + si;
            let ev = eval_prior_unconstrained(position[p_idx], prior.sigma);
            sigma_vals[si] = ev.value;
            sigma_dx[si] = ev.dx_du;
            logp += ev.logp_plus_logjac;
            grad[p_idx] += ev.d_logp_du;
        }

        let lag_len = self.spec.max_lag + 1;
        let mut roi_m = vec![0.0; m];
        let mut roi_dx = vec![0.0; m];
        let mut eta_m = vec![0.0; m];
        let mut eta_dx = vec![0.0; m];
        let mut alpha_dx = vec![0.0; m];
        let mut ec_dx = vec![0.0; m];

        let mut weights_f32 = vec![0.0f32; (m * lag_len).max(1)];
        let mut dweights_f32 = vec![0.0f32; (m * lag_len).max(1)];
        let mut ec_slope_f32 = vec![0.0f32; (m * 2).max(2)];
        let mut w_tmp = vec![0.0f64; lag_len];
        let mut dw_tmp = vec![0.0f64; lag_len];

        for mi in 0..m {
            let ev_roi = eval_prior_unconstrained(position[l.roi_m.start + mi], prior.roi_m.at(mi));
            roi_m[mi] = ev_roi.value;
            roi_dx[mi] = ev_roi.dx_du;
            logp += ev_roi.logp_plus_logjac;
            grad[l.roi_m.start + mi] += ev_roi.d_logp_du;

            if g > 1 {
                let ev_eta =
                    eval_prior_unconstrained(position[l.eta_m.start + mi], prior.eta_m.at(mi));
                eta_m[mi] = ev_eta.value;
                eta_dx[mi] = ev_eta.dx_du;
                logp += ev_eta.logp_plus_logjac;
                grad[l.eta_m.start + mi] += ev_eta.d_logp_du;
            }
            let ev_a =
                eval_prior_unconstrained(position[l.alpha_m.start + mi], prior.alpha_m.at(mi));
            alpha_dx[mi] = ev_a.dx_du;
            logp += ev_a.logp_plus_logjac;
            grad[l.alpha_m.start + mi] += ev_a.d_logp_du;

            let ev_e = eval_prior_unconstrained(position[l.ec_m.start + mi], prior.ec_m.at(mi));
            ec_dx[mi] = ev_e.dx_du;
            logp += ev_e.logp_plus_logjac;
            grad[l.ec_m.start + mi] += ev_e.d_logp_du;

            let slope_val = match prior.slope_m.at(mi) {
                Distribution::Deterministic { value } => value,
                dist => eval_prior_unconstrained(position[l.slope_m.start + mi], dist).value,
            };

            adstock_weights_and_grad_into(
                ev_a.value,
                self.spec.max_lag,
                self.spec.adstock_decay_type,
                &mut w_tmp,
                &mut dw_tmp,
            );
            for s in 0..lag_len {
                weights_f32[mi * lag_len + s] = w_tmp[s] as f32;
                dweights_f32[mi * lag_len + s] = dw_tmp[s] as f32;
            }
            ec_slope_f32[mi * 2] = ev_e.value as f32;
            ec_slope_f32[mi * 2 + 1] = slope_val as f32;
        }
        if g > 1 {
            for idx in 0..(g * m) {
                let p_idx = l.z_gm.start + idx;
                let ev = eval_prior_unconstrained(position[p_idx], std_normal);
                logp += ev.logp_plus_logjac;
                grad[p_idx] += ev.d_logp_du;
            }
        }

        // 2. GPU（Metal / Vulkan）上で f32 メディア変換と偏微分を一括実行
        let (h_all_f32, da_all_f32, dec_all_f32) =
            self.run_gpu_media_transform(&weights_f32, &dweights_f32, &ec_slope_f32)?;

        // 3. CPU f64 での ROI 再パラメータ化・期待値・対数尤度・逆伝播集約（混合精度）
        let mu_t = self.knot_basis.interpolate(&knot_vals);
        let mut mu_gt = vec![0.0; g * t];
        for gi in 0..g {
            for ti in 0..t {
                let idx = gi * t + ti;
                let mut val = tau_g[gi] + mu_t[ti];
                if c > 0 {
                    let base = idx * c;
                    let gc_base = gi * c;
                    for ci in 0..c {
                        val += gamma_gc[gc_base + ci] * self.controls_scaled[base + ci];
                    }
                }
                mu_gt[idx] = val;
            }
        }

        let mut beta_g_all = vec![vec![0.0; g]; m];
        let mut w_g_all = vec![vec![1.0; g]; m];
        let mut m_sum_all = vec![vec![0.0; g]; m];
        let mut denom_all = vec![1.0; m];

        for mi in 0..m {
            let ch_base = mi * g * t;
            for gi in 0..g {
                let mut s_g = 0.0;
                for ti in 0..t {
                    let gt_idx = gi * t + ti;
                    s_g += self.revenue_scale_gt[gt_idx] * (h_all_f32[ch_base + gt_idx] as f64);
                }
                m_sum_all[mi][gi] = s_g;
            }
            let target_inc = roi_m[mi] * self.total_cost_m[mi];
            match self.spec.media_effects_dist {
                MediaEffectsDist::LogNormal => {
                    let mut d = 0.0;
                    for gi in 0..g {
                        let z = if g > 1 {
                            position[l.z_gm.start + gi * m + mi]
                        } else {
                            0.0
                        };
                        let w = (eta_m[mi] * z).exp();
                        w_g_all[mi][gi] = w;
                        d += w * m_sum_all[mi][gi];
                    }
                    denom_all[mi] = d;
                    let ratio = target_inc / d;
                    for gi in 0..g {
                        let bg = ratio * w_g_all[mi][gi];
                        beta_g_all[mi][gi] = bg;
                        for ti in 0..t {
                            let gt_idx = gi * t + ti;
                            mu_gt[gt_idx] += bg * (h_all_f32[ch_base + gt_idx] as f64);
                        }
                    }
                }
                MediaEffectsDist::Normal => {
                    let mut d = 0.0;
                    let mut z_m = 0.0;
                    for gi in 0..g {
                        let z = if g > 1 {
                            position[l.z_gm.start + gi * m + mi]
                        } else {
                            0.0
                        };
                        d += m_sum_all[mi][gi];
                        z_m += z * m_sum_all[mi][gi];
                    }
                    denom_all[mi] = d;
                    let bm = (target_inc - eta_m[mi] * z_m) / d;
                    for gi in 0..g {
                        let z = if g > 1 {
                            position[l.z_gm.start + gi * m + mi]
                        } else {
                            0.0
                        };
                        let bg = bm + eta_m[mi] * z;
                        beta_g_all[mi][gi] = bg;
                        for ti in 0..t {
                            let gt_idx = gi * t + ti;
                            mu_gt[gt_idx] += bg * (h_all_f32[ch_base + gt_idx] as f64);
                        }
                    }
                }
            }
        }

        let mut grad_mu_gt = vec![0.0; g * t];
        let mut grad_sigma = vec![0.0; sigma_len];
        for gi in 0..g {
            let si = if self.spec.unique_sigma_for_each_geo {
                gi
            } else {
                0
            };
            let sig = sigma_vals[si];
            let inv_sig = 1.0 / sig;
            let inv_var = inv_sig * inv_sig;
            let log_sig = sig.ln();
            for ti in 0..t {
                let idx = gi * t + ti;
                let resid = self.kpi_scaled[idx] - mu_gt[idx];
                logp += -log_sig - 0.5 * resid * resid * inv_var;
                grad_mu_gt[idx] = resid * inv_var;
                grad_sigma[si] += -inv_sig + resid * resid * inv_var * inv_sig;
            }
        }

        for si in 0..sigma_len {
            grad[l.sigma.start + si] += grad_sigma[si] * sigma_dx[si];
        }
        let mut grad_mu_t = vec![0.0; t];
        let mut grad_gamma = vec![0.0; c];
        let mut grad_xi_c = vec![0.0; c];
        for gi in 0..g {
            let mut sum_tau = 0.0;
            let mut sum_gc = vec![0.0; c];
            for ti in 0..t {
                let idx = gi * t + ti;
                let g_gt = grad_mu_gt[idx];
                sum_tau += g_gt;
                grad_mu_t[ti] += g_gt;
                if c > 0 {
                    let base = idx * c;
                    for ci in 0..c {
                        sum_gc[ci] += g_gt * self.controls_scaled[base + ci];
                    }
                }
            }
            if gi >= 1 {
                grad[l.tau_g_excl_baseline.start + (gi - 1)] += sum_tau * tau_dx[gi];
            }
            for ci in 0..c {
                grad_gamma[ci] += sum_gc[ci];
                if g > 1 {
                    let z_idx = l.z_gc.start + gi * c + ci;
                    grad_xi_c[ci] += sum_gc[ci] * position[z_idx];
                    grad[z_idx] += sum_gc[ci] * xi_c[ci];
                }
            }
        }
        let mut grad_knot = vec![0.0; l.n_knots];
        self.knot_basis.backprop_add(&grad_mu_t, &mut grad_knot);
        for k in 0..l.n_knots {
            grad[l.knot_values.start + k] += grad_knot[k] * knot_dx[k];
        }
        for ci in 0..c {
            grad[l.gamma_c.start + ci] += grad_gamma[ci] * gamma_dx[ci];
            if g > 1 {
                grad[l.xi_c.start + ci] += grad_xi_c[ci] * xi_c_dx[ci];
            }
        }

        for mi in 0..m {
            let ch_base = mi * g * t;
            let mut grad_beta_g = vec![0.0; g];
            for gi in 0..g {
                let mut acc = 0.0;
                for ti in 0..t {
                    let gt_idx = gi * t + ti;
                    acc += grad_mu_gt[gt_idx] * (h_all_f32[ch_base + gt_idx] as f64);
                }
                grad_beta_g[gi] = acc;
            }

            let mut grad_m_sum_g = vec![0.0; g];
            let grad_roi;
            let mut grad_eta = 0.0;
            match self.spec.media_effects_dist {
                MediaEffectsDist::LogNormal => {
                    // beta_g = roi * cost * w_g / Σ_g w_g * M_g,  w_g = exp(eta * z_g)
                    let s_beta: f64 = (0..g).map(|gi| grad_beta_g[gi] * beta_g_all[mi][gi]).sum();
                    grad_roi = s_beta / roi_m[mi];
                    let grad_denom = -s_beta / denom_all[mi];
                    for gi in 0..g {
                        grad_m_sum_g[gi] = grad_denom * w_g_all[mi][gi];
                        if g > 1 {
                            let z_idx = l.z_gm.start + gi * m + mi;
                            let z = position[z_idx];
                            let d_log_w = grad_beta_g[gi] * beta_g_all[mi][gi]
                                + grad_denom * w_g_all[mi][gi] * m_sum_all[mi][gi];
                            grad_eta += d_log_w * z;
                            grad[z_idx] += d_log_w * eta_m[mi];
                        }
                    }
                }
                MediaEffectsDist::Normal => {
                    // beta_g = bm + eta * z_g,
                    // bm = (roi * cost - eta * Σ_g z_g M_g) / Σ_g M_g
                    let d = denom_all[mi];
                    let eta = eta_m[mi];
                    let grad_bm: f64 = grad_beta_g.iter().sum();
                    grad_roi = grad_bm * self.total_cost_m[mi] / d;
                    let z_of = |gi: usize| {
                        if g > 1 {
                            position[l.z_gm.start + gi * m + mi]
                        } else {
                            0.0
                        }
                    };
                    let bm = beta_g_all[mi][0] - eta * z_of(0);
                    let grad_denom = -grad_bm * bm / d;
                    for gi in 0..g {
                        let z = z_of(gi);
                        grad_m_sum_g[gi] = grad_denom - grad_bm * eta * z / d;
                        if g > 1 {
                            let z_idx = l.z_gm.start + gi * m + mi;
                            grad_eta += grad_beta_g[gi] * z - grad_bm * z * m_sum_all[mi][gi] / d;
                            grad[z_idx] +=
                                eta * (grad_beta_g[gi] - grad_bm * m_sum_all[mi][gi] / d);
                        }
                    }
                }
            }
            grad[l.roi_m.start + mi] += grad_roi * roi_dx[mi];
            if g > 1 {
                grad[l.eta_m.start + mi] += grad_eta * eta_dx[mi];
            }

            let mut g_alpha = 0.0;
            let mut g_ec = 0.0;
            for gi in 0..g {
                let bg = beta_g_all[mi][gi];
                let gm_s = grad_m_sum_g[gi];
                for ti in 0..t {
                    let gt_idx = gi * t + ti;
                    let d_h = grad_mu_gt[gt_idx] * bg + gm_s * self.revenue_scale_gt[gt_idx];
                    g_alpha += d_h * (da_all_f32[ch_base + gt_idx] as f64);
                    g_ec += d_h * (dec_all_f32[ch_base + gt_idx] as f64);
                }
            }
            grad[l.alpha_m.start + mi] += g_alpha * alpha_dx[mi];
            grad[l.ec_m.start + mi] += g_ec * ec_dx[mi];
        }

        Ok(logp)
    }
}
