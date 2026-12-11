//! ロング形式（縦持ち）CSV から `InputData` を構築するローダー。

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Array2D, Array3D, DataError, InputData};

/// CSV の各列と Meridian 変数の対応定義。
#[derive(Debug, Clone)]
pub struct CsvSchema {
    /// 地域列名。`None` の場合は全国単一モデル（単一地域 `"national"`）として読み込む。
    pub geo_column: Option<String>,
    /// 時点列名（辞書順で時系列昇順になる形式、例: `YYYY-MM-DD`）。
    pub time_column: String,
    /// 成果指標（KPI）列名。
    pub kpi_column: String,
    /// 地域人口列名。`None` の場合は全地域 `1.0` として扱う。
    pub population_column: Option<String>,
    /// KPI 1 単位あたりの収益列名（任意）。
    pub revenue_per_kpi_column: Option<String>,
    /// チャネルごとの `(チャネル名, 投下量列名, 広告費列名)` の組。
    pub media_channels: Vec<MediaColumnSpec>,
    /// 統制変数の列名リスト（GQV 等を含む）。
    pub control_columns: Vec<String>,
    /// Reach & Frequency チャネル列指定（任意）。
    pub rf_channels: Vec<RfColumnSpec>,
    /// オーガニックメディア列指定（任意）。
    pub organic_media_channels: Vec<OrganicMediaColumnSpec>,
    /// 非メディア施策（プロモ・フラグ等）の列名リスト（任意）。
    pub non_media_treatment_columns: Vec<String>,
}

/// 1 つの有料メディアチャネルに対応する CSV 列指定。
#[derive(Debug, Clone)]
pub struct MediaColumnSpec {
    pub channel_name: String,
    pub media_column: String,
    pub spend_column: String,
}

/// 1 つの Reach & Frequency チャネルに対応する CSV 列指定。
#[derive(Debug, Clone)]
pub struct RfColumnSpec {
    pub channel_name: String,
    pub reach_column: String,
    pub frequency_column: String,
    pub spend_column: String,
}

/// 1 つのオーガニックメディアチャネルに対応する CSV 列指定。
#[derive(Debug, Clone)]
pub struct OrganicMediaColumnSpec {
    pub channel_name: String,
    pub media_column: String,
}

/// ファイルパスからロング形式 CSV を読み込み、`InputData` を構築・検証する。
pub fn load_csv_from_path(
    path: impl AsRef<Path>,
    schema: &CsvSchema,
) -> Result<InputData, DataError> {
    let file = File::open(path.as_ref())
        .map_err(|e| DataError::IoError(format!("{}: {e}", path.as_ref().display())))?;
    load_csv_from_reader(BufReader::new(file), schema)
}

/// 文字列の CSV 内容から `InputData` を構築・検証する。
pub fn load_csv_from_str(csv_text: &str, schema: &CsvSchema) -> Result<InputData, DataError> {
    load_csv_from_reader(csv_text.as_bytes(), schema)
}

/// `BufRead` からロング形式 CSV を読み込み、`InputData` を構築・検証する。
pub fn load_csv_from_reader<R: BufRead>(
    reader: R,
    schema: &CsvSchema,
) -> Result<InputData, DataError> {
    let mut lines = reader.lines();
    let header_line = loop {
        match lines.next() {
            Some(Ok(line)) if !line.trim().is_empty() => break line,
            Some(Ok(_)) => continue,
            Some(Err(e)) => return Err(DataError::IoError(e.to_string())),
            None => return Err(DataError::CsvParseError("CSV が空です".into())),
        }
    };

    let headers = parse_csv_line(&header_line)?;
    let col_index: HashMap<&str, usize> = headers
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();

    let find_col = |name: &str| -> Result<usize, DataError> {
        col_index.get(name).copied().ok_or_else(|| {
            DataError::CsvParseError(format!("必須列 '{name}' がヘッダに見つかりません"))
        })
    };

    let geo_idx = schema.geo_column.as_deref().map(find_col).transpose()?;
    let time_idx = find_col(&schema.time_column)?;
    let kpi_idx = find_col(&schema.kpi_column)?;
    let pop_idx = schema
        .population_column
        .as_deref()
        .map(find_col)
        .transpose()?;
    let rpk_idx = schema
        .revenue_per_kpi_column
        .as_deref()
        .map(find_col)
        .transpose()?;

    let mut media_indices = Vec::with_capacity(schema.media_channels.len());
    for spec in &schema.media_channels {
        media_indices.push((find_col(&spec.media_column)?, find_col(&spec.spend_column)?));
    }

    let mut control_indices = Vec::with_capacity(schema.control_columns.len());
    for name in &schema.control_columns {
        control_indices.push(find_col(name)?);
    }

    let mut rf_indices = Vec::with_capacity(schema.rf_channels.len());
    for spec in &schema.rf_channels {
        rf_indices.push((
            find_col(&spec.reach_column)?,
            find_col(&spec.frequency_column)?,
            find_col(&spec.spend_column)?,
        ));
    }

    let mut organic_indices = Vec::with_capacity(schema.organic_media_channels.len());
    for spec in &schema.organic_media_channels {
        organic_indices.push(find_col(&spec.media_column)?);
    }

    let mut non_media_indices = Vec::with_capacity(schema.non_media_treatment_columns.len());
    for name in &schema.non_media_treatment_columns {
        non_media_indices.push(find_col(name)?);
    }

    // パース済み行を収集
    struct ParsedRow {
        geo: String,
        time: String,
        kpi: f64,
        population: f64,
        rpk: Option<f64>,
        media: Vec<f64>,
        spend: Vec<f64>,
        controls: Vec<f64>,
        reach: Vec<f64>,
        frequency: Vec<f64>,
        rf_spend: Vec<f64>,
        organic_media: Vec<f64>,
        non_media: Vec<f64>,
    }

    let mut rows = Vec::new();
    let mut geo_set = BTreeSet::new();
    let mut time_set = BTreeSet::new();

    for (line_no, line_res) in lines.enumerate() {
        let line = line_res.map_err(|e| DataError::IoError(e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line)?;
        if fields.len() != headers.len() {
            return Err(DataError::CsvParseError(format!(
                "{} 行目の列数がヘッダと一致しません: expected={}, actual={}",
                line_no + 2,
                headers.len(),
                fields.len()
            )));
        }

        let parse_f64 = |idx: usize, col_name: &str| -> Result<f64, DataError> {
            fields[idx].trim().parse::<f64>().map_err(|e| {
                DataError::CsvParseError(format!(
                    "{} 行目 列 '{col_name}' の数値パース失敗 ('{}'): {e}",
                    line_no + 2,
                    fields[idx]
                ))
            })
        };

        let geo = match geo_idx {
            Some(i) => fields[i].trim().to_string(),
            None => "national".to_string(),
        };
        let time = fields[time_idx].trim().to_string();
        let kpi = parse_f64(kpi_idx, &schema.kpi_column)?;
        let population = match pop_idx {
            Some(i) => parse_f64(
                i,
                schema.population_column.as_deref().unwrap_or("population"),
            )?,
            None => 1.0,
        };
        let rpk = match rpk_idx {
            Some(i) => Some(parse_f64(
                i,
                schema
                    .revenue_per_kpi_column
                    .as_deref()
                    .unwrap_or("revenue_per_kpi"),
            )?),
            None => None,
        };

        let mut media = Vec::with_capacity(media_indices.len());
        let mut spend = Vec::with_capacity(media_indices.len());
        for (ch_i, &(m_i, s_i)) in media_indices.iter().enumerate() {
            media.push(parse_f64(m_i, &schema.media_channels[ch_i].media_column)?);
            spend.push(parse_f64(s_i, &schema.media_channels[ch_i].spend_column)?);
        }

        let mut controls = Vec::with_capacity(control_indices.len());
        for (c_i, &col_i) in control_indices.iter().enumerate() {
            controls.push(parse_f64(col_i, &schema.control_columns[c_i])?);
        }

        let mut reach = Vec::with_capacity(rf_indices.len());
        let mut frequency = Vec::with_capacity(rf_indices.len());
        let mut rf_spend = Vec::with_capacity(rf_indices.len());
        for (r_i, &(rc_i, fr_i, sp_i)) in rf_indices.iter().enumerate() {
            reach.push(parse_f64(rc_i, &schema.rf_channels[r_i].reach_column)?);
            frequency.push(parse_f64(fr_i, &schema.rf_channels[r_i].frequency_column)?);
            rf_spend.push(parse_f64(sp_i, &schema.rf_channels[r_i].spend_column)?);
        }

        let mut organic_media = Vec::with_capacity(organic_indices.len());
        for (o_i, &col_i) in organic_indices.iter().enumerate() {
            organic_media.push(parse_f64(
                col_i,
                &schema.organic_media_channels[o_i].media_column,
            )?);
        }

        let mut non_media = Vec::with_capacity(non_media_indices.len());
        for (n_i, &col_i) in non_media_indices.iter().enumerate() {
            non_media.push(parse_f64(col_i, &schema.non_media_treatment_columns[n_i])?);
        }

        geo_set.insert(geo.clone());
        time_set.insert(time.clone());
        rows.push(ParsedRow {
            geo,
            time,
            kpi,
            population,
            rpk,
            media,
            spend,
            controls,
            reach,
            frequency,
            rf_spend,
            organic_media,
            non_media,
        });
    }

    if rows.is_empty() {
        return Err(DataError::CsvParseError(
            "CSV にデータ行がありません".into(),
        ));
    }

    let geos: Vec<String> = geo_set.into_iter().collect();
    let times: Vec<String> = time_set.into_iter().collect();
    let g = geos.len();
    let t = times.len();
    let m = schema.media_channels.len();
    let c = schema.control_columns.len();
    let rf_n = schema.rf_channels.len();
    let om_n = schema.organic_media_channels.len();
    let nm_n = schema.non_media_treatment_columns.len();

    let geo_to_idx: HashMap<&str, usize> = geos
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let time_to_idx: HashMap<&str, usize> = times
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();

    let mut seen = vec![false; g * t];
    let mut kpi = Array2D::zeros(g, t);
    let mut revenue_per_kpi = rpk_idx.map(|_| Array2D::zeros(g, t));
    let mut population = vec![None::<f64>; g];
    let mut media = Array3D::zeros(g, t, m);
    let mut media_spend = Array3D::zeros(g, t, m);
    let mut controls = if c > 0 {
        Some(Array3D::zeros(g, t, c))
    } else {
        None
    };
    let mut reach = if rf_n > 0 {
        Some(Array3D::zeros(g, t, rf_n))
    } else {
        None
    };
    let mut frequency = if rf_n > 0 {
        Some(Array3D::zeros(g, t, rf_n))
    } else {
        None
    };
    let mut rf_spend = if rf_n > 0 {
        Some(Array3D::zeros(g, t, rf_n))
    } else {
        None
    };
    let mut organic_media = if om_n > 0 {
        Some(Array3D::zeros(g, t, om_n))
    } else {
        None
    };
    let mut non_media_data = if nm_n > 0 {
        Some(Array3D::zeros(g, t, nm_n))
    } else {
        None
    };

    for row in rows {
        let gi = geo_to_idx[row.geo.as_str()];
        let ti = time_to_idx[row.time.as_str()];
        let cell = gi * t + ti;
        if seen[cell] {
            return Err(DataError::ValidationError(format!(
                "重複する (geo='{}', time='{}') 行が存在します",
                row.geo, row.time
            )));
        }
        seen[cell] = true;

        kpi.set(gi, ti, row.kpi);
        if let (Some(rpk_arr), Some(rpk_val)) = (revenue_per_kpi.as_mut(), row.rpk) {
            rpk_arr.set(gi, ti, rpk_val);
        }
        match population[gi] {
            None => population[gi] = Some(row.population),
            Some(prev) if (prev - row.population).abs() > 1e-9 => {
                return Err(DataError::ValidationError(format!(
                    "地域 '{}' の population が時点間で一致しません ({prev} vs {})",
                    row.geo, row.population
                )));
            }
            Some(_) => {}
        }
        for mi in 0..m {
            media.set(gi, ti, mi, row.media[mi]);
            media_spend.set(gi, ti, mi, row.spend[mi]);
        }
        if let Some(ctrl_arr) = controls.as_mut() {
            for ci in 0..c {
                ctrl_arr.set(gi, ti, ci, row.controls[ci]);
            }
        }
        if let (Some(rc_arr), Some(fr_arr), Some(sp_arr)) =
            (reach.as_mut(), frequency.as_mut(), rf_spend.as_mut())
        {
            for ri in 0..rf_n {
                rc_arr.set(gi, ti, ri, row.reach[ri]);
                fr_arr.set(gi, ti, ri, row.frequency[ri]);
                sp_arr.set(gi, ti, ri, row.rf_spend[ri]);
            }
        }
        if let Some(om_arr) = organic_media.as_mut() {
            for oi in 0..om_n {
                om_arr.set(gi, ti, oi, row.organic_media[oi]);
            }
        }
        if let Some(nm_arr) = non_media_data.as_mut() {
            for ni in 0..nm_n {
                nm_arr.set(gi, ti, ni, row.non_media[ni]);
            }
        }
    }

    if let Some(missing_idx) = seen.iter().position(|&v| !v) {
        let gi = missing_idx / t;
        let ti = missing_idx % t;
        return Err(DataError::ValidationError(format!(
            "欠損している (geo='{}', time='{}') セルがあります",
            geos[gi], times[ti]
        )));
    }

    let input = InputData {
        geos,
        media_times: times.clone(),
        times,
        media_channels: schema
            .media_channels
            .iter()
            .map(|s| s.channel_name.clone())
            .collect(),
        control_variables: schema.control_columns.clone(),
        kpi,
        revenue_per_kpi,
        population: population.into_iter().map(|v| v.unwrap_or(1.0)).collect(),
        media,
        media_spend,
        controls,
        rf_channels: schema
            .rf_channels
            .iter()
            .map(|s| s.channel_name.clone())
            .collect(),
        reach,
        frequency,
        rf_spend,
        organic_media_channels: schema
            .organic_media_channels
            .iter()
            .map(|s| s.channel_name.clone())
            .collect(),
        organic_media,
        non_media_treatments: schema.non_media_treatment_columns.clone(),
        non_media_data,
    };

    input.validate()?;
    Ok(input)
}

/// 1 行の CSV を RFC 4180 の基本規則（ダブルクォートおよび `""` エスケープ）に従って分割する。
fn parse_csv_line(line: &str) -> Result<Vec<String>, DataError> {
    let line = line.trim_end_matches('\r');
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                ',' => {
                    fields.push(std::mem::take(&mut current));
                }
                '"' if current.is_empty() => {
                    in_quotes = true;
                }
                _ => current.push(ch),
            }
        }
    }

    if in_quotes {
        return Err(DataError::CsvParseError(
            "閉じられていないダブルクォートがあります".into(),
        ));
    }

    fields.push(current);
    Ok(fields)
}

/// `mmm-studio` / 公式 Meridian 互換の `data_config` JSON 構造。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataConfigJson {
    pub coord_to_columns: CoordToColumnsJson,
    #[serde(default)]
    pub media_to_channel: HashMap<String, String>,
    #[serde(default)]
    pub media_spend_to_channel: HashMap<String, String>,
    #[serde(default)]
    pub reach_to_channel: HashMap<String, String>,
    #[serde(default)]
    pub frequency_to_channel: HashMap<String, String>,
    #[serde(default)]
    pub rf_spend_to_channel: HashMap<String, String>,
}

/// `data_config.json` 内の `coord_to_columns` セクション。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoordToColumnsJson {
    pub geo: Option<String>,
    pub time: String,
    pub kpi: String,
    pub population: Option<String>,
    pub revenue_per_kpi: Option<String>,
    #[serde(default)]
    pub media: Vec<String>,
    #[serde(default)]
    pub media_spend: Vec<String>,
    #[serde(default)]
    pub controls: Vec<String>,
    #[serde(default)]
    pub reach: Vec<String>,
    #[serde(default)]
    pub frequency: Vec<String>,
    #[serde(default)]
    pub rf_spend: Vec<String>,
    #[serde(default)]
    pub organic_media: Vec<String>,
    #[serde(default)]
    pub non_media_treatments: Vec<String>,
}

impl DataConfigJson {
    /// JSON 文字列から `DataConfigJson` をパースする。
    pub fn from_json_str(text: &str) -> Result<Self, DataError> {
        serde_json::from_str(text)
            .map_err(|e| DataError::CsvParseError(format!("data_config JSON エラー: {e}")))
    }

    /// `CsvSchema` へ変換する。
    pub fn to_csv_schema(&self) -> Result<CsvSchema, DataError> {
        let mut channel_to_media: HashMap<String, String> = HashMap::new();
        let mut channel_to_spend: HashMap<String, String> = HashMap::new();

        if !self.media_to_channel.is_empty() && !self.media_spend_to_channel.is_empty() {
            for (col, ch) in &self.media_to_channel {
                channel_to_media.insert(ch.clone(), col.clone());
            }
            for (col, ch) in &self.media_spend_to_channel {
                channel_to_spend.insert(ch.clone(), col.clone());
            }
        } else if self.coord_to_columns.media.len() == self.coord_to_columns.media_spend.len() {
            for (m_col, s_col) in self
                .coord_to_columns
                .media
                .iter()
                .zip(self.coord_to_columns.media_spend.iter())
            {
                channel_to_media.insert(m_col.clone(), m_col.clone());
                channel_to_spend.insert(m_col.clone(), s_col.clone());
            }
        } else {
            return Err(DataError::CsvParseError(
                "data_config の media / media_spend 列指定が整合していません".into(),
            ));
        }

        let mut channel_names: Vec<String> = channel_to_media.keys().cloned().collect();
        channel_names.sort();

        let mut media_channels = Vec::with_capacity(channel_names.len());
        for ch in channel_names {
            let media_column = channel_to_media[&ch].clone();
            let spend_column = channel_to_spend.get(&ch).cloned().ok_or_else(|| {
                DataError::CsvParseError(format!(
                    "チャネル '{ch}' に対応する media_spend 列が data_config にありません"
                ))
            })?;
            media_channels.push(MediaColumnSpec {
                channel_name: ch,
                media_column,
                spend_column,
            });
        }

        let mut rf_channels = Vec::new();
        if !self.reach_to_channel.is_empty()
            && !self.frequency_to_channel.is_empty()
            && !self.rf_spend_to_channel.is_empty()
        {
            let mut ch_to_reach: HashMap<String, String> = HashMap::new();
            let mut ch_to_freq: HashMap<String, String> = HashMap::new();
            let mut ch_to_spend: HashMap<String, String> = HashMap::new();
            for (col, ch) in &self.reach_to_channel {
                ch_to_reach.insert(ch.clone(), col.clone());
            }
            for (col, ch) in &self.frequency_to_channel {
                ch_to_freq.insert(ch.clone(), col.clone());
            }
            for (col, ch) in &self.rf_spend_to_channel {
                ch_to_spend.insert(ch.clone(), col.clone());
            }
            let mut rf_names: Vec<String> = ch_to_reach.keys().cloned().collect();
            rf_names.sort();
            for ch in rf_names {
                let reach_column = ch_to_reach[&ch].clone();
                let frequency_column = ch_to_freq.get(&ch).cloned().ok_or_else(|| {
                    DataError::CsvParseError(format!(
                        "R&F チャネル '{ch}' に対応する frequency 列がありません"
                    ))
                })?;
                let spend_column = ch_to_spend.get(&ch).cloned().ok_or_else(|| {
                    DataError::CsvParseError(format!(
                        "R&F チャネル '{ch}' に対応する rf_spend 列がありません"
                    ))
                })?;
                rf_channels.push(RfColumnSpec {
                    channel_name: ch,
                    reach_column,
                    frequency_column,
                    spend_column,
                });
            }
        } else if !self.coord_to_columns.reach.is_empty() {
            if self.coord_to_columns.reach.len() != self.coord_to_columns.frequency.len()
                || self.coord_to_columns.reach.len() != self.coord_to_columns.rf_spend.len()
            {
                return Err(DataError::CsvParseError(
                    "data_config の reach / frequency / rf_spend 列数が一致しません".into(),
                ));
            }
            for i in 0..self.coord_to_columns.reach.len() {
                rf_channels.push(RfColumnSpec {
                    channel_name: self.coord_to_columns.reach[i].clone(),
                    reach_column: self.coord_to_columns.reach[i].clone(),
                    frequency_column: self.coord_to_columns.frequency[i].clone(),
                    spend_column: self.coord_to_columns.rf_spend[i].clone(),
                });
            }
        }

        let organic_media_channels: Vec<OrganicMediaColumnSpec> = self
            .coord_to_columns
            .organic_media
            .iter()
            .map(|col| OrganicMediaColumnSpec {
                channel_name: col.clone(),
                media_column: col.clone(),
            })
            .collect();

        Ok(CsvSchema {
            geo_column: self.coord_to_columns.geo.clone(),
            time_column: self.coord_to_columns.time.clone(),
            kpi_column: self.coord_to_columns.kpi.clone(),
            population_column: self.coord_to_columns.population.clone(),
            revenue_per_kpi_column: self.coord_to_columns.revenue_per_kpi.clone(),
            media_channels,
            control_columns: self.coord_to_columns.controls.clone(),
            rf_channels,
            organic_media_channels,
            non_media_treatment_columns: self.coord_to_columns.non_media_treatments.clone(),
        })
    }
}

/// `InputData` をロング形式 CSV と `mmm-studio` 互換の `data_config.json` へ書き出す。
pub fn write_input_data_csv_and_config(
    inp: &InputData,
    out_csv: impl AsRef<Path>,
    out_data_config: Option<&Path>,
) -> Result<(), DataError> {
    let mut csv = String::from("geo,time,kpi,population");
    for ch in &inp.media_channels {
        csv.push_str(&format!(",{ch}_imp,{ch}_spend"));
    }
    for ctrl in &inp.control_variables {
        csv.push_str(&format!(",{ctrl}"));
    }
    for rch in &inp.rf_channels {
        csv.push_str(&format!(",{rch}_reach,{rch}_freq,{rch}_spend"));
    }
    for och in &inp.organic_media_channels {
        csv.push_str(&format!(",{och}"));
    }
    for nm in &inp.non_media_treatments {
        csv.push_str(&format!(",{nm}"));
    }
    csv.push('\n');

    for gi in 0..inp.n_geos() {
        for ti in 0..inp.n_times() {
            csv.push_str(&format!(
                "{},{},{:.6},{:.2}",
                inp.geos[gi],
                inp.times[ti],
                inp.kpi.get(gi, ti),
                inp.population[gi]
            ));
            for mi in 0..inp.n_media_channels() {
                csv.push_str(&format!(
                    ",{:.6},{:.6}",
                    inp.media.get(gi, ti, mi),
                    inp.media_spend.get(gi, ti, mi)
                ));
            }
            if let Some(ctrl) = &inp.controls {
                for ci in 0..inp.n_controls() {
                    csv.push_str(&format!(",{:.6}", ctrl.get(gi, ti, ci)));
                }
            }
            if let (Some(rc), Some(fr), Some(sp)) = (&inp.reach, &inp.frequency, &inp.rf_spend) {
                for ri in 0..inp.n_rf_channels() {
                    csv.push_str(&format!(
                        ",{:.6},{:.6},{:.6}",
                        rc.get(gi, ti, ri),
                        fr.get(gi, ti, ri),
                        sp.get(gi, ti, ri)
                    ));
                }
            }
            if let Some(om) = &inp.organic_media {
                for oi in 0..inp.n_organic_media_channels() {
                    csv.push_str(&format!(",{:.6}", om.get(gi, ti, oi)));
                }
            }
            if let Some(nm) = &inp.non_media_data {
                for ni in 0..inp.n_non_media_treatments() {
                    csv.push_str(&format!(",{:.6}", nm.get(gi, ti, ni)));
                }
            }
            csv.push('\n');
        }
    }
    fs::write(out_csv.as_ref(), csv)
        .map_err(|e| DataError::IoError(format!("{}: {e}", out_csv.as_ref().display())))?;

    if let Some(cfg_path) = out_data_config {
        let mut media_to_channel = HashMap::new();
        let mut media_spend_to_channel = HashMap::new();
        let mut media_cols = Vec::new();
        let mut spend_cols = Vec::new();
        for ch in &inp.media_channels {
            let m_col = format!("{ch}_imp");
            let s_col = format!("{ch}_spend");
            media_to_channel.insert(m_col.clone(), ch.clone());
            media_spend_to_channel.insert(s_col.clone(), ch.clone());
            media_cols.push(m_col);
            spend_cols.push(s_col);
        }

        let mut reach_to_channel = HashMap::new();
        let mut frequency_to_channel = HashMap::new();
        let mut rf_spend_to_channel = HashMap::new();
        let mut reach_cols = Vec::new();
        let mut freq_cols = Vec::new();
        let mut rf_spend_cols = Vec::new();
        for rch in &inp.rf_channels {
            let rc_col = format!("{rch}_reach");
            let fr_col = format!("{rch}_freq");
            let sp_col = format!("{rch}_spend");
            reach_to_channel.insert(rc_col.clone(), rch.clone());
            frequency_to_channel.insert(fr_col.clone(), rch.clone());
            rf_spend_to_channel.insert(sp_col.clone(), rch.clone());
            reach_cols.push(rc_col);
            freq_cols.push(fr_col);
            rf_spend_cols.push(sp_col);
        }

        let cfg = DataConfigJson {
            coord_to_columns: CoordToColumnsJson {
                geo: Some("geo".into()),
                time: "time".into(),
                kpi: "kpi".into(),
                population: Some("population".into()),
                revenue_per_kpi: None,
                media: media_cols,
                media_spend: spend_cols,
                controls: inp.control_variables.clone(),
                reach: reach_cols,
                frequency: freq_cols,
                rf_spend: rf_spend_cols,
                organic_media: inp.organic_media_channels.clone(),
                non_media_treatments: inp.non_media_treatments.clone(),
            },
            media_to_channel,
            media_spend_to_channel,
            reach_to_channel,
            frequency_to_channel,
            rf_spend_to_channel,
        };
        let cfg_json = serde_json::to_string_pretty(&cfg)
            .map_err(|e| DataError::CsvParseError(format!("data_config シリアライズ失敗: {e}")))?;
        fs::write(cfg_path, cfg_json)
            .map_err(|e| DataError::IoError(format!("{}: {e}", cfg_path.display())))?;
    }

    Ok(())
}
