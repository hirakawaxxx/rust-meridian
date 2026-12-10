//! 学習済みモデル（入力データ・モデル仕様・事後トレース）の JSON 保存・復元。

use std::fs;
use std::path::Path;

use meridian_backend::{ConstrainedParams, CpuF64Backend};
use meridian_data::InputData;
use meridian_model::ModelSpec;
use meridian_sampler::PosteriorTrace;
use serde::{Deserialize, Serialize};

use crate::AnalysisError;

/// 学習済みモデルを 1 ファイルで保存・復元するためのコンテナ。
///
/// `mmm-studio` の `FIT_STAGE=postprocess` のように、学習済みトレースを再読み込みして
/// 診断・集計・予算最適化のみを再実行する用途に対応する。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedModel {
    pub meridian_version: String,
    pub input: InputData,
    pub spec: ModelSpec,
    pub trace: PosteriorTrace,
}

impl FittedModel {
    pub fn new(input: InputData, spec: ModelSpec, trace: PosteriorTrace) -> Self {
        Self {
            meridian_version: format!("rust-meridian {}", env!("CARGO_PKG_VERSION")),
            input,
            spec,
            trace,
        }
    }

    /// 学習済みモデルを JSON ファイルへ保存する。
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), AnalysisError> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| AnalysisError::Serialization(e.to_string()))?;
        fs::write(path.as_ref(), json)
            .map_err(|e| AnalysisError::InvalidInput(format!("{}: {e}", path.as_ref().display())))
    }

    /// JSON ファイルから学習済みモデルを復元する。
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, AnalysisError> {
        let content = fs::read_to_string(path.as_ref()).map_err(|e| {
            AnalysisError::InvalidInput(format!("{}: {e}", path.as_ref().display()))
        })?;
        let model: Self = serde_json::from_str(&content)
            .map_err(|e| AnalysisError::Serialization(e.to_string()))?;
        model
            .input
            .validate()
            .map_err(|e| AnalysisError::InvalidInput(e.to_string()))?;
        Ok(model)
    }

    /// 非制約事後トレースを制約パラメータ `ConstrainedParams` へ復元する。
    pub fn constrained_draws(&self) -> Result<Vec<Vec<ConstrainedParams>>, AnalysisError> {
        let backend = CpuF64Backend::new(&self.input, self.spec.clone(), None)
            .map_err(|e| AnalysisError::InvalidInput(e.to_string()))?;
        self.trace
            .constrained_draws(&backend)
            .map_err(|e| AnalysisError::InvalidInput(e.to_string()))
    }
}
