//! `ModelSpec` JSON および `model_spec_kwargs` / `priors` 形式 JSON からのパーサー。

use serde_json::Value;

use crate::{AdstockDecayType, Distribution, MediaEffectsDist, ModelSpec, PriorParam, PriorType};

impl ModelSpec {
    /// 直接の `ModelSpec` JSON または `model_spec_kwargs` / `priors` 形式 JSON
    /// （`{"model_spec_kwargs": {...}, "priors": {...}}`）を解釈して `ModelSpec` を構築する。
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let val: Value =
            serde_json::from_str(text).map_err(|e| format!("spec JSON エラー: {e}"))?;
        if let Ok(spec) = serde_json::from_value::<ModelSpec>(val.clone()) {
            return Ok(spec);
        }

        let kwargs = val.get("model_spec_kwargs").unwrap_or(&val);
        let mut spec = ModelSpec::default();

        if let Some(v) = kwargs.get("max_lag").and_then(|v| v.as_u64()) {
            spec.max_lag = v as usize;
        }
        if let Some(v) = kwargs.get("hill_before_adstock").and_then(|v| v.as_bool()) {
            spec.hill_before_adstock = v;
        }
        if let Some(v) = kwargs
            .get("unique_sigma_for_each_geo")
            .and_then(|v| v.as_bool())
        {
            spec.unique_sigma_for_each_geo = v;
        }
        if let Some(v) = kwargs.get("baseline_geo").and_then(|v| v.as_u64()) {
            spec.baseline_geo = Some(v as usize);
        }
        if let Some(k) = kwargs.get("knots") {
            if let Some(n) = k.as_u64() {
                spec.n_knots = Some(n as usize);
            } else if let Some(arr) = k.as_array() {
                let mut pos = Vec::with_capacity(arr.len());
                for elem in arr {
                    let idx = elem.as_u64().ok_or_else(|| {
                        "knots 配列の要素は非負整数である必要があります".to_string()
                    })?;
                    pos.push(idx as usize);
                }
                spec.knot_positions = Some(pos);
            }
        }
        if let Some(s) = kwargs.get("media_effects_dist").and_then(|v| v.as_str()) {
            spec.media_effects_dist = match s {
                "normal" => MediaEffectsDist::Normal,
                "log_normal" => MediaEffectsDist::LogNormal,
                other => return Err(format!("未対応の media_effects_dist: {other}")),
            };
        }
        if let Some(s) = kwargs.get("media_prior_type").and_then(|v| v.as_str()) {
            spec.media_prior_type = parse_prior_type(s)?;
        }
        if let Some(s) = kwargs.get("rf_prior_type").and_then(|v| v.as_str()) {
            spec.rf_prior_type = parse_prior_type(s)?;
        }
        if let Some(s) = kwargs.get("adstock_decay_spec").and_then(|v| v.as_str()) {
            spec.adstock_decay_type = match s {
                "geometric" => AdstockDecayType::Geometric,
                "binomial" => AdstockDecayType::Binomial,
                other => return Err(format!("未対応の adstock_decay_spec: {other}")),
            };
        }

        if let Some(priors) = val.get("priors").and_then(|v| v.as_object()) {
            for (param_name, item) in priors {
                let parsed = parse_prior_param(item)?;
                match param_name.as_str() {
                    "tau_g_excl_baseline" => spec.prior.tau_g_excl_baseline = parsed.at(0),
                    "knot_values" => spec.prior.knot_values = parsed.at(0),
                    "gamma_c" => spec.prior.gamma_c = parsed.at(0),
                    "xi_c" => spec.prior.xi_c = parsed.at(0),
                    "sigma" => spec.prior.sigma = parsed.at(0),
                    "roi_m" => spec.prior.roi_m = parsed,
                    "beta_m" => spec.prior.beta_m = parsed,
                    "eta_m" => spec.prior.eta_m = parsed,
                    "alpha_m" => spec.prior.alpha_m = parsed,
                    "ec_m" => spec.prior.ec_m = parsed,
                    "slope_m" => spec.prior.slope_m = parsed,
                    "roi_rf" => spec.prior.roi_rf = parsed,
                    "beta_rf" => spec.prior.beta_rf = parsed,
                    "eta_rf" => spec.prior.eta_rf = parsed,
                    "alpha_rf" => spec.prior.alpha_rf = parsed,
                    "ec_rf" => spec.prior.ec_rf = parsed,
                    "slope_rf" => spec.prior.slope_rf = parsed,
                    "beta_om" => spec.prior.beta_om = parsed,
                    "eta_om" => spec.prior.eta_om = parsed,
                    "alpha_om" => spec.prior.alpha_om = parsed,
                    "ec_om" => spec.prior.ec_om = parsed,
                    "slope_om" => spec.prior.slope_om = parsed,
                    "gamma_n" => spec.prior.gamma_n = parsed.at(0),
                    "xi_n" => spec.prior.xi_n = parsed.at(0),
                    other => return Err(format!("未対応の prior パラメータ名: {other}")),
                }
            }
        }

        Ok(spec)
    }
}

fn parse_prior_type(s: &str) -> Result<PriorType, String> {
    match s {
        "roi" => Ok(PriorType::Roi),
        "coefficient" => Ok(PriorType::Coefficient),
        other => Err(format!("未対応の prior_type: {other}")),
    }
}

/// `{"distribution": "LogNormal", "kwargs": {"loc": 0.2, "scale": 0.9}}` 形式（配列も可）を `PriorParam` へ変換する。
fn parse_prior_param(item: &Value) -> Result<PriorParam, String> {
    let dist_name = item
        .get("distribution")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "prior に distribution キーがありません".to_string())?;
    let kwargs = item
        .get("kwargs")
        .or_else(|| item.get("parameters"))
        .and_then(|v| v.as_object())
        .ok_or_else(|| "prior に kwargs / parameters がありません".to_string())?;

    // 配列引数があれば最大長にブロードキャストして PerElement を生成
    let max_len = kwargs
        .values()
        .filter_map(|v| v.as_array().map(|a| a.len()))
        .max()
        .unwrap_or(1);

    let get_f64 = |key: &str, idx: usize| -> Result<f64, String> {
        let v = kwargs
            .get(key)
            .ok_or_else(|| format!("分布 '{dist_name}' に必須パラメータ '{key}' がありません"))?;
        if let Some(num) = v.as_f64() {
            Ok(num)
        } else if let Some(arr) = v.as_array() {
            let elem = arr
                .get(idx)
                .or_else(|| arr.first())
                .ok_or_else(|| format!("パラメータ '{key}' の配列が空です"))?;
            elem.as_f64()
                .ok_or_else(|| format!("パラメータ '{key}[{idx}]' が数値ではありません"))
        } else {
            Err(format!("パラメータ '{key}' の型が不正です"))
        }
    };

    let build_one = |idx: usize| -> Result<Distribution, String> {
        match dist_name {
            "Normal" => Ok(Distribution::Normal {
                loc: get_f64("loc", idx)?,
                scale: get_f64("scale", idx)?,
            }),
            "HalfNormal" => Ok(Distribution::HalfNormal {
                scale: get_f64("scale", idx)?,
            }),
            "LogNormal" => Ok(Distribution::LogNormal {
                loc: get_f64("loc", idx)?,
                scale: get_f64("scale", idx)?,
            }),
            "Uniform" => Ok(Distribution::Uniform {
                low: get_f64("low", idx)?,
                high: get_f64("high", idx)?,
            }),
            "TruncatedNormal" => Ok(Distribution::TruncatedNormal {
                loc: get_f64("loc", idx)?,
                scale: get_f64("scale", idx)?,
                low: get_f64("low", idx)?,
                high: get_f64("high", idx)?,
            }),
            "Beta" => Ok(Distribution::Beta {
                concentration1: get_f64("concentration1", idx)?,
                concentration0: get_f64("concentration0", idx)?,
            }),
            "Gamma" => Ok(Distribution::Gamma {
                concentration: get_f64("concentration", idx)?,
                rate: get_f64("rate", idx)?,
            }),
            "Deterministic" => Ok(Distribution::Deterministic {
                value: get_f64("loc", idx).or_else(|_| get_f64("value", idx))?,
            }),
            other => Err(format!("未対応の分布名: {other}")),
        }
    };

    if max_len == 1 {
        Ok(PriorParam::Scalar(build_one(0)?))
    } else {
        let mut out = Vec::with_capacity(max_len);
        for i in 0..max_len {
            out.push(build_one(i)?);
        }
        Ok(PriorParam::PerElement(out))
    }
}
