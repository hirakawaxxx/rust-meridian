//! 入力データ構造・検証・CSV ローダー・合成データ生成を担うクレート。

pub mod csv_loader;
pub mod input_data;
pub mod synthetic;
pub mod tensor;
pub mod transformers;

pub use csv_loader::{
    CoordToColumnsJson, CsvSchema, DataConfigJson, MediaColumnSpec, OrganicMediaColumnSpec,
    RfColumnSpec, load_csv_from_path, load_csv_from_reader, load_csv_from_str,
    write_input_data_csv_and_config,
};
pub use input_data::InputData;
pub use synthetic::{
    SyntheticChannelParams, SyntheticConfig, SyntheticDataset, SyntheticRfChannelParams,
    generate_synthetic_dataset,
};
pub use tensor::{Array2D, Array3D};
pub use transformers::{ControlTransformer, KpiTransformer, MediaTransformer, ScaledInputData};

use thiserror::Error;

/// データ読み込み・検証時のエラー。
#[derive(Debug, Error)]
pub enum DataError {
    #[error("入力データの次元が不正です: {0}")]
    InvalidDimensions(String),

    #[error("データ検証エラー: {0}")]
    ValidationError(String),

    #[error("有限でない値（NaN / Inf）が含まれています: {0}")]
    NonFiniteValue(String),

    #[error("CSV パースエラー: {0}")]
    CsvParseError(String),

    #[error("I/O エラー: {0}")]
    IoError(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_csv() -> &'static str {
        "\
geo,time,kpi,population,tv_imp,tv_spend,search_imp,search_spend,holiday
east,2026-01-05,1000.0,10000.0,500.0,200.0,300.0,150.0,0.0
east,2026-01-12,1100.0,10000.0,600.0,240.0,320.0,160.0,1.0
west,2026-01-05,2000.0,20000.0,900.0,360.0,700.0,350.0,0.0
west,2026-01-12,2150.0,20000.0,950.0,380.0,710.0,355.0,1.0
"
    }

    fn sample_schema() -> CsvSchema {
        CsvSchema {
            geo_column: Some("geo".into()),
            time_column: "time".into(),
            kpi_column: "kpi".into(),
            population_column: Some("population".into()),
            revenue_per_kpi_column: None,
            media_channels: vec![
                MediaColumnSpec {
                    channel_name: "tv".into(),
                    media_column: "tv_imp".into(),
                    spend_column: "tv_spend".into(),
                },
                MediaColumnSpec {
                    channel_name: "search".into(),
                    media_column: "search_imp".into(),
                    spend_column: "search_spend".into(),
                },
            ],
            control_columns: vec!["holiday".into()],
            rf_channels: vec![],
            organic_media_channels: vec![],
            non_media_treatment_columns: vec![],
        }
    }

    #[test]
    fn load_multi_geo_csv_succeeds() {
        let data = load_csv_from_str(sample_csv(), &sample_schema()).expect("valid csv");
        assert_eq!(data.n_geos(), 2);
        assert_eq!(data.n_times(), 2);
        assert_eq!(data.n_media_channels(), 2);
        assert_eq!(data.n_controls(), 1);
        assert!(!data.is_national());
        assert_eq!(data.geos, vec!["east", "west"]);
        assert_eq!(data.kpi.get(0, 1), 1100.0);
        assert_eq!(data.kpi.get(1, 0), 2000.0);
        assert_eq!(data.media.get(1, 1, 0), 950.0);
        assert_eq!(data.controls.as_ref().unwrap().get(0, 1, 0), 1.0);
    }

    #[test]
    fn load_national_csv_without_geo_column() {
        let csv = "\
time,kpi,tv_imp,tv_spend
2026-01-05,500.0,100.0,50.0
2026-01-12,550.0,120.0,60.0
";
        let schema = CsvSchema {
            geo_column: None,
            time_column: "time".into(),
            kpi_column: "kpi".into(),
            population_column: None,
            revenue_per_kpi_column: None,
            media_channels: vec![MediaColumnSpec {
                channel_name: "tv".into(),
                media_column: "tv_imp".into(),
                spend_column: "tv_spend".into(),
            }],
            control_columns: vec![],
            rf_channels: vec![],
            organic_media_channels: vec![],
            non_media_treatment_columns: vec![],
        };
        let data = load_csv_from_str(csv, &schema).expect("national csv");
        assert!(data.is_national());
        assert_eq!(data.population, vec![1.0]);
        assert!(data.controls.is_none());
    }

    #[test]
    fn reject_missing_panel_cell() {
        let csv = "\
geo,time,kpi,population,tv_imp,tv_spend
east,2026-01-05,1000.0,10000.0,500.0,200.0
east,2026-01-12,1100.0,10000.0,600.0,240.0
west,2026-01-05,2000.0,20000.0,900.0,360.0
";
        let schema = CsvSchema {
            geo_column: Some("geo".into()),
            time_column: "time".into(),
            kpi_column: "kpi".into(),
            population_column: Some("population".into()),
            revenue_per_kpi_column: None,
            media_channels: vec![MediaColumnSpec {
                channel_name: "tv".into(),
                media_column: "tv_imp".into(),
                spend_column: "tv_spend".into(),
            }],
            control_columns: vec![],
            rf_channels: vec![],
            organic_media_channels: vec![],
            non_media_treatment_columns: vec![],
        };
        let err = load_csv_from_str(csv, &schema).unwrap_err();
        assert!(matches!(err, DataError::ValidationError(_)));
    }

    #[test]
    fn reject_negative_media_and_non_positive_population() {
        let mut data = load_csv_from_str(sample_csv(), &sample_schema()).unwrap();
        data.media.set(0, 0, 0, -1.0);
        assert!(matches!(
            data.validate(),
            Err(DataError::ValidationError(_))
        ));

        let mut data2 = load_csv_from_str(sample_csv(), &sample_schema()).unwrap();
        data2.population[0] = 0.0;
        assert!(matches!(
            data2.validate(),
            Err(DataError::ValidationError(_))
        ));

        let mut data3 = load_csv_from_str(sample_csv(), &sample_schema()).unwrap();
        data3.kpi.set(0, 0, f64::NAN);
        assert!(matches!(
            data3.validate(),
            Err(DataError::NonFiniteValue(_))
        ));
    }

    #[test]
    fn generate_synthetic_multi_geo_and_national() {
        let ds =
            generate_synthetic_dataset(SyntheticConfig::default()).expect("multi geo synthetic");
        assert_eq!(ds.input.n_geos(), 5);
        assert_eq!(ds.input.n_times(), 52);
        assert_eq!(ds.input.n_media_channels(), 2);
        assert!(ds.true_roi_m.iter().all(|&r| r > 0.0 && r.is_finite()));

        let national_cfg = SyntheticConfig {
            n_geos: 1,
            n_times: 26,
            n_controls: 0,
            ..Default::default()
        };
        let ds_nat = generate_synthetic_dataset(national_cfg).expect("national synthetic");
        assert!(ds_nat.input.is_national());
        assert!(ds_nat.input.controls.is_none());
    }

    #[test]
    fn scaled_input_roundtrip_and_statistics() {
        let ds = generate_synthetic_dataset(SyntheticConfig::default()).unwrap();
        let scaled = ScaledInputData::from_input(&ds.input, Some(&[true])).expect("scale");

        // KPI: 平均 0・標準偏差 1 になっていること
        let kpi_vals = scaled.kpi_scaled.as_slice();
        let mean = kpi_vals.iter().sum::<f64>() / (kpi_vals.len() as f64);
        let var =
            kpi_vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (kpi_vals.len() as f64);
        assert!(mean.abs() < 1e-12, "kpi mean={mean}");
        assert!((var.sqrt() - 1.0).abs() < 1e-12, "kpi std={}", var.sqrt());

        // KPI 往復一致
        let kpi_restored = scaled.kpi_transformer.inverse(&scaled.kpi_scaled).unwrap();
        for (&orig, &rest) in ds.input.kpi.as_slice().iter().zip(kpi_restored.as_slice()) {
            assert!((orig - rest).abs() < 1e-8, "kpi mismatch: {orig} vs {rest}");
        }

        // Media 往復一致 & 非ゼロ中央値が 1.0 になっていること
        let media_restored = scaled
            .media_transformer
            .inverse(&scaled.media_scaled)
            .unwrap();
        for (&orig, &rest) in ds
            .input
            .media
            .as_slice()
            .iter()
            .zip(media_restored.as_slice())
        {
            assert!(
                (orig - rest).abs() < 1e-8,
                "media mismatch: {orig} vs {rest}"
            );
        }
        let (g, tm, m) = scaled.media_scaled.shape();
        for mi in 0..m {
            let mut pos: Vec<f64> = Vec::new();
            for gi in 0..g {
                for ti in 0..tm {
                    let v = scaled.media_scaled.get(gi, ti, mi);
                    if v > 0.0 {
                        pos.push(v);
                    }
                }
            }
            pos.sort_by(|a, b| a.total_cmp(b));
            let med = if pos.len() % 2 == 1 {
                pos[pos.len() / 2]
            } else {
                0.5 * (pos[pos.len() / 2 - 1] + pos[pos.len() / 2])
            };
            assert!((med - 1.0).abs() < 1e-12, "channel {mi} median={med}");
        }

        // Controls 往復一致
        let ctrl_orig = ds.input.controls.as_ref().unwrap();
        let ctrl_scaled = scaled.controls_scaled.as_ref().unwrap();
        let ctrl_restored = scaled
            .control_transformer
            .as_ref()
            .unwrap()
            .inverse(ctrl_scaled)
            .unwrap();
        for (&orig, &rest) in ctrl_orig.as_slice().iter().zip(ctrl_restored.as_slice()) {
            assert!(
                (orig - rest).abs() < 1e-8,
                "ctrl mismatch: {orig} vs {rest}"
            );
        }
    }

    #[test]
    fn transformer_edge_cases_all_zero_media_and_constant_control() {
        // 全ゼロチャネル + 定数統制変数 + 単一地域
        let kpi = Array2D::from_vec(1, 3, vec![10.0, 20.0, 30.0]).unwrap();
        let pop = vec![1.0];
        let media = Array3D::from_vec(1, 3, 2, vec![0.0, 2.0, 0.0, 4.0, 0.0, 6.0]).unwrap();
        let controls = Array3D::from_vec(1, 3, 1, vec![5.0, 5.0, 5.0]).unwrap();

        let m_tr = MediaTransformer::fit(&media, &pop).unwrap();
        assert_eq!(m_tr.medians, vec![1.0, 4.0]);
        let m_scaled = m_tr.forward(&media).unwrap();
        assert_eq!(m_scaled.get(0, 0, 0), 0.0);
        assert_eq!(m_scaled.get(0, 1, 1), 1.0);

        let c_tr = ControlTransformer::fit(&controls, &pop, None).unwrap();
        assert_eq!(c_tr.stds, vec![1.0]);
        let c_scaled = c_tr.forward(&controls).unwrap();
        assert!(c_scaled.as_slice().iter().all(|&v| v == 0.0));
        let c_restored = c_tr.inverse(&c_scaled).unwrap();
        assert!(
            c_restored
                .as_slice()
                .iter()
                .all(|&v| (v - 5.0).abs() < 1e-12)
        );

        // 増分逆変換の検証（切片 mean を足さずに std * pop だけ掛かる）
        let k_tr = KpiTransformer::fit(&kpi, &pop).unwrap();
        let delta = Array2D::from_vec(1, 3, vec![1.0, 0.0, -1.0]).unwrap();
        let delta_inv = k_tr.inverse_incremental(&delta).unwrap();
        assert!((delta_inv.get(0, 0) - k_tr.std).abs() < 1e-12);
        assert_eq!(delta_inv.get(0, 1), 0.0);

        // 定数 KPI はエラーになること
        let const_kpi = Array2D::from_vec(1, 3, vec![10.0, 10.0, 10.0]).unwrap();
        assert!(matches!(
            KpiTransformer::fit(&const_kpi, &pop),
            Err(DataError::ValidationError(_))
        ));
    }

    #[test]
    fn load_full_feature_csv_with_rf_organic_and_non_media() {
        let csv = "\
geo,time,kpi,population,tv_imp,tv_spend,gqv,rf_reach,rf_freq,rf_spend,org0,promo0
east,2026-01-05,1000.0,10000.0,500.0,200.0,1.2,400.0,2.5,100.0,300.0,0.0
east,2026-01-12,1100.0,10000.0,600.0,240.0,1.5,450.0,2.8,120.0,320.0,1.0
west,2026-01-05,2000.0,20000.0,900.0,360.0,0.9,700.0,2.1,180.0,500.0,0.0
west,2026-01-12,2150.0,20000.0,950.0,380.0,1.1,750.0,2.4,200.0,510.0,1.0
";
        let schema = CsvSchema {
            geo_column: Some("geo".into()),
            time_column: "time".into(),
            kpi_column: "kpi".into(),
            population_column: Some("population".into()),
            revenue_per_kpi_column: None,
            media_channels: vec![MediaColumnSpec {
                channel_name: "tv".into(),
                media_column: "tv_imp".into(),
                spend_column: "tv_spend".into(),
            }],
            control_columns: vec!["gqv".into()],
            rf_channels: vec![RfColumnSpec {
                channel_name: "yt".into(),
                reach_column: "rf_reach".into(),
                frequency_column: "rf_freq".into(),
                spend_column: "rf_spend".into(),
            }],
            organic_media_channels: vec![OrganicMediaColumnSpec {
                channel_name: "org0".into(),
                media_column: "org0".into(),
            }],
            non_media_treatment_columns: vec!["promo0".into()],
        };
        let data = load_csv_from_str(csv, &schema).expect("full feature csv");
        assert_eq!(data.n_rf_channels(), 1);
        assert_eq!(data.n_organic_media_channels(), 1);
        assert_eq!(data.n_non_media_treatments(), 1);
        assert_eq!(data.reach.as_ref().unwrap().get(1, 1, 0), 750.0);
        assert_eq!(data.frequency.as_ref().unwrap().get(0, 1, 0), 2.8);
        assert_eq!(data.organic_media.as_ref().unwrap().get(1, 0, 0), 500.0);
        assert_eq!(data.non_media_data.as_ref().unwrap().get(0, 1, 0), 1.0);
    }
}
