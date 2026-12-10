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
