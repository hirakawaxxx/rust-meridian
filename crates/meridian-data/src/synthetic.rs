//! パラメータ復元テストやベンチマーク用の合成 MMM データ生成器。

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::{Array2D, Array3D, DataError, InputData};

/// 合成データ生成の設定。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticConfig {
    /// 地域数 `G`（1 以上）。
    pub n_geos: usize,
    /// 期間数 `T`（週次を想定、1 以上）。
    pub n_times: usize,
    /// チャネルごとの真のパラメータ（長さ `M`）。
    pub channels: Vec<SyntheticChannelParams>,
    /// 統制変数数 `C`。
    pub n_controls: usize,
    /// アドストック最大遅延 `max_lag`。
    pub max_lag: usize,
    /// 観測ノイズ標準偏差（1 人あたりスケール）。
    pub noise_sigma: f64,
    /// 乱数シード。
    pub seed: u64,
}

/// 1 チャネルあたりの真のパラメータ。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticChannelParams {
    pub name: String,
    /// 幾何アドストック減衰率 `alpha` in `[0, 1)`。
    pub alpha: f64,
    /// ヒル関数半飽和点 `ec` > 0。
    pub ec: f64,
    /// ヒル関数傾き `slope` > 0。
    pub slope: f64,
    /// 地域共通のメディア効果係数 `beta_m` > 0。
    pub beta: f64,
    /// 1 単位メディアあたりの単価（広告費 = 投下量 × 単価）。
    pub unit_cost: f64,
}

/// 生成された合成データセットと真のパラメータ。
#[derive(Debug, Clone)]
pub struct SyntheticDataset {
    pub input: InputData,
    pub true_tau_g: Vec<f64>,
    pub true_mu_t: Vec<f64>,
    pub true_gamma_c: Vec<f64>,
    pub true_roi_m: Vec<f64>,
    pub config: SyntheticConfig,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        Self {
            n_geos: 5,
            n_times: 52,
            channels: vec![
                SyntheticChannelParams {
                    name: "channel_0".into(),
                    alpha: 0.4,
                    ec: 1.0,
                    slope: 1.0,
                    beta: 0.6,
                    unit_cost: 1.0,
                },
                SyntheticChannelParams {
                    name: "channel_1".into(),
                    alpha: 0.7,
                    ec: 1.2,
                    slope: 1.0,
                    beta: 0.4,
                    unit_cost: 1.5,
                },
            ],
            n_controls: 1,
            max_lag: 4,
            noise_sigma: 0.05,
            seed: 42,
        }
    }
}

/// 設定に基づき、真のパラメータが既知の合成 MMM データを生成する。
pub fn generate_synthetic_dataset(config: SyntheticConfig) -> Result<SyntheticDataset, DataError> {
    let g = config.n_geos;
    let t = config.n_times;
    let m = config.channels.len();
    let c = config.n_controls;

    if g == 0 || t == 0 {
        return Err(DataError::InvalidDimensions(
            "n_geos と n_times は 1 以上である必要があります".into(),
        ));
    }

    let mut rng = StdRng::seed_from_u64(config.seed);

    let geos: Vec<String> = (0..g).map(|i| format!("geo_{i:02}")).collect();
    let times: Vec<String> = (0..t).map(|i| format!("t_{i:04}")).collect();
    let media_channels: Vec<String> = config.channels.iter().map(|ch| ch.name.clone()).collect();
    let control_variables: Vec<String> = (0..c).map(|i| format!("control_{i}")).collect();

    // 地域人口（対数一様分布相当で大小バリエーションを付与。単一地域は 1.0）
    let population: Vec<f64> = if g == 1 {
        vec![1.0]
    } else {
        (0..g)
            .map(|_| (10.0_f64.powf(rng.random_range(4.0..6.0))).round())
            .collect()
    };

    // 真の地域切片（基準地域 0 は 0.0）
    let mut true_tau_g = vec![0.0; g];
    for val in true_tau_g.iter_mut().skip(1) {
        *val = sample_std_normal(&mut rng) * 0.3;
    }

    // 真の時間トレンド + 季節性
    let true_mu_t: Vec<f64> = (0..t)
        .map(|ti| {
            let trend = 0.005 * (ti as f64);
            let season = 0.25 * (2.0 * std::f64::consts::PI * (ti as f64) / 52.0).sin();
            2.0 + trend + season
        })
        .collect();

    // 統制変数と係数
    let true_gamma_c: Vec<f64> = (0..c).map(|_| sample_std_normal(&mut rng) * 0.2).collect();
    let mut controls = if c > 0 {
        Some(Array3D::zeros(g, t, c))
    } else {
        None
    };
    if let Some(ctrl_arr) = controls.as_mut() {
        for gi in 0..g {
            for ti in 0..t {
                for ci in 0..c {
                    ctrl_arr.set(gi, ti, ci, sample_std_normal(&mut rng));
                }
            }
        }
    }

    // 1 人あたりメディア投下量（非負、一部ゼロ含む）と生データ
    let mut per_capita_media = Array3D::zeros(g, t, m);
    let mut media = Array3D::zeros(g, t, m);
    let mut media_spend = Array3D::zeros(g, t, m);
    for gi in 0..g {
        let pop = population[gi];
        for ti in 0..t {
            for mi in 0..m {
                let raw_pc = if rng.random_range(0.0..1.0) < 0.1 {
                    0.0
                } else {
                    rng.random_range(0.2..2.5)
                };
                per_capita_media.set(gi, ti, mi, raw_pc);
                let total_units = raw_pc * pop;
                media.set(gi, ti, mi, total_units);
                media_spend.set(gi, ti, mi, total_units * config.channels[mi].unit_cost);
            }
        }
    }

    // 幾何アドストック + ヒル変換を適用し、KPI と真の ROI を算出
    let mut kpi = Array2D::zeros(g, t);
    let mut total_incremental = vec![0.0; m];
    let mut total_spend = vec![0.0; m];

    for gi in 0..g {
        let pop = population[gi];
        for ti in 0..t {
            let mut mean_pc = true_tau_g[gi] + true_mu_t[ti];

            if let Some(ref ctrl_arr) = controls {
                for ci in 0..c {
                    mean_pc += true_gamma_c[ci] * ctrl_arr.get(gi, ti, ci);
                }
            }

            for (mi, ch) in config.channels.iter().enumerate() {
                let mut weighted_sum = 0.0;
                let mut weight_norm = 0.0;
                for lag in 0..=config.max_lag {
                    let w = ch.alpha.powi(lag as i32);
                    weight_norm += w;
                    if ti >= lag {
                        weighted_sum += w * per_capita_media.get(gi, ti - lag, mi);
                    }
                }
                let adstocked = if weight_norm > 0.0 {
                    weighted_sum / weight_norm
                } else {
                    0.0
                };
                let hill = if adstocked <= 0.0 {
                    0.0
                } else {
                    1.0 / (1.0 + (adstocked / ch.ec).powf(-ch.slope))
                };
                let effect_pc = ch.beta * hill;
                mean_pc += effect_pc;
                total_incremental[mi] += effect_pc * pop;
                total_spend[mi] += media_spend.get(gi, ti, mi);
            }

            let y_pc = mean_pc + sample_std_normal(&mut rng) * config.noise_sigma;
            kpi.set(gi, ti, y_pc * pop);
        }
    }

    let true_roi_m: Vec<f64> = total_incremental
        .iter()
        .zip(total_spend.iter())
        .map(|(&inc, &spend)| if spend > 0.0 { inc / spend } else { 0.0 })
        .collect();

    let input = InputData {
        geos,
        media_times: times.clone(),
        times,
        media_channels,
        control_variables,
        kpi,
        revenue_per_kpi: None,
        population,
        media,
        media_spend,
        controls,
        rf_channels: Vec::new(),
        reach: None,
        frequency: None,
        rf_spend: None,
        organic_media_channels: Vec::new(),
        organic_media: None,
        non_media_treatments: Vec::new(),
        non_media_data: None,
    };
    input.validate()?;

    Ok(SyntheticDataset {
        input,
        true_tau_g,
        true_mu_t,
        true_gamma_c,
        true_roi_m,
        config,
    })
}

/// Box-Muller 法で標準正規乱数を 1 つ生成する。
fn sample_std_normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.random_range(f64::EPSILON..1.0);
    let u2: f64 = rng.random_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}
