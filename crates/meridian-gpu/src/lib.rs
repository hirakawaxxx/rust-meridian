//! `wgpu`（macOS: Metal / Linux・Windows: Vulkan）による GPU アクセラレーションバックエンド。
//!
//! 1. `WgpuF32Backend`: `LogPosteriorBackend` を実装する混合精度（GPU `f32` + CPU `f64`）バックエンド。
//! 2. `gpu_response_grid`: 全ドロー × 全支出倍率の応答グリッドを GPU コンピュートシェーダーで一括並列計算。

pub mod backend;
pub mod grid;

pub use backend::{GpuDeviceInfo, WgpuF32Backend};
pub use grid::gpu_build_response_grid;

use thiserror::Error;

/// GPU 初期化・実行時のエラー。
#[derive(Debug, Error)]
pub enum GpuError {
    #[error("利用可能な GPU アダプタが見つかりません")]
    NoAdapter,

    #[error("GPU デバイスの初期化に失敗しました: {0}")]
    DeviceRequest(String),

    #[error("GPU バッファの読み戻しに失敗しました: {0}")]
    BufferMap(String),

    #[error("入力データが不正です: {0}")]
    InvalidInput(String),
}

/// 高性能 GPU アダプタを選び、`label` 付きのデバイスとキューを取得する。
fn request_device(label: &str) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), GpuError> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|_| GpuError::NoAdapter)?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;
    Ok((adapter, device, queue))
}
