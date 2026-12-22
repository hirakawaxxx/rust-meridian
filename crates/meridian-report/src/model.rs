//! モデルのレポートのデータ。
//!
//! 定義は Meridian の `Analyzer` に合わせる: ベースラインは、メディアを 0、非メディア施策を最小値に
//! したときの期待成果。貢献の割合の分母は、期待成果の事後平均。

use meridian_analysis::{AnalysisError, AnalysisReport, quantile_sorted};
use meridian_backend::{ConstrainedParams, CpuF64Backend};
use meridian_data::InputData;
use meridian_model::{ModelSpec, PriorType, adstock_weights_into, hill_value};
use rayon::prelude::*;
use serde::Serialize;

use crate::optimization::{CURVE, Curve};
use crate::response::{Channel, Response, Scratch, outcome_per_kpi};
use crate::review::{self, Check};
use crate::{Context, Estimate};

/// 貢献の 1 項目。費用に関する値は有料メディアだけが持つ。
#[derive(Debug, Clone, Serialize)]
pub struct Contributor {
    pub name: String,
    /// `paid` / `organic` / `non_media`
    pub kind: &'static str,
    pub incremental: Estimate,
    /// 期待成果に占める割合。
    pub share: f64,
    /// 期間ごとの増分成果（事後平均）。
    pub weekly: Vec<f64>,
    pub paid: Option<Paid>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Paid {
    pub spend: f64,
    pub spend_share: f64,
    pub roi: Estimate,
    pub mroi: Estimate,
    /// 増分 KPI 1 単位あたりの費用。
    pub cpik: Estimate,
    /// 投下量（インプレッションなど）の合計。R&F はリーチ × フリークエンシー。
    pub media_units: f64,
    /// ROI の事前分布の 5% 点と 95% 点。ROI に事前分布を置かないモデルでは `None`。
    pub prior_roi: Option<(f64, f64)>,
    pub curve: Curve,
    /// アドストックの重み。ラグ 0 を 1 とした事後平均。
    pub adstock: Vec<f64>,
    /// `hill_x` の各点での Hill 変換後の値（事後平均）。
    pub hill: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Weekly {
    pub actual: Vec<f64>,
    pub expected: Vec<Estimate>,
    pub baseline: Vec<f64>,
    /// 全地域がホールドアウトの期間。
    pub holdout: Vec<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Fit {
    /// `national` / `geo`
    pub scope: &'static str,
    /// `all` / `train` / `test`
    pub set: &'static str,
    pub r2: f64,
    pub mape: f64,
    pub wmape: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Total {
    pub observed: f64,
    pub expected: f64,
    pub spend: f64,
    /// 有料メディアの増分成果の合計。
    pub incremental: Estimate,
    pub roi: Estimate,
    pub cpik: Estimate,
    pub baseline_share: Estimate,
}

#[derive(Debug, Clone, Serialize)]
pub struct Parameter {
    pub name: String,
    pub r_hat: f64,
    pub ess: f64,
    pub mean: f64,
    pub lo: f64,
    pub hi: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Diagnostics {
    pub n_chains: usize,
    pub n_draws: usize,
    pub divergences: usize,
    pub max_r_hat: f64,
    pub min_ess: f64,
    pub parameters: Vec<Parameter>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelReport {
    pub schema_version: u32,
    pub context: Context,
    pub times: Vec<String>,
    pub contributors: Vec<Contributor>,
    pub total: Total,
    pub weekly: Weekly,
    pub fit: Vec<Fit>,
    pub hill_x: Vec<f64>,
    pub diagnostics: Diagnostics,
    /// Meridian の model review。収束していなければ収束の 1 件だけ。
    pub checks: Vec<Check>,
    pub spec: Vec<(String, String)>,
}

/// サンプルごとの合計と、期間ごとの平均の途中の和。
#[derive(Default)]
struct Decomposed {
    /// `[サンプル][期間]`
    expected: Vec<Vec<f64>>,
    baseline: Vec<Vec<f64>>,
    /// `[サンプル][項目]`
    totals: Vec<Vec<f64>>,
    /// `[項目 × 期間]` の和
    weekly: Vec<f64>,
    /// `[地域 × 期間]` の期待成果の和
    geo: Vec<f64>,
}

fn add(a: &mut [f64], b: &[f64]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
}

fn decompose(resp: &Response, channels: &[Channel], backend: &CpuF64Backend) -> Decomposed {
    let input = resp.input;
    let (g, t) = (input.n_geos(), input.n_times());
    let (c, n) = (input.n_controls(), input.n_non_media_treatments());
    let k = channels.len() + n;
    let kpi_mean = resp.scaled.kpi_transformer.mean / resp.scaled.kpi_transformer.std;
    let controls = resp.scaled.controls_scaled.as_ref();
    let non_media = resp.scaled.non_media_scaled.as_ref();
    let minimum: Vec<f64> = (0..n)
        .map(|ni| {
            let a = non_media.expect("n > 0");
            (0..g * t)
                .map(|i| a.get(i / t, i % t, ni))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let one = |p: &ConstrainedParams, d: &mut Decomposed| {
        let mut mu_t = vec![0.0; t];
        backend
            .knot_basis()
            .interpolate_into(&p.knot_values, &mut mu_t);
        let (mut expected, mut baseline) = (vec![0.0; t], vec![0.0; t]);
        let mut totals = vec![0.0; k];
        let (mut s, mut out) = (Scratch::default(), vec![0.0; t]);
        for gi in 0..g {
            let row = gi * t..(gi + 1) * t;
            let scale = &resp.scale_gt[row.clone()];
            for ti in 0..t {
                let mut mu = kpi_mean + p.tau_g[gi] + mu_t[ti];
                for ci in 0..c {
                    mu += p.gamma_gc[gi * c + ci] * controls.expect("c > 0").get(gi, ti, ci);
                }
                for ni in 0..n {
                    mu += p.gamma_gn[gi * n + ni] * minimum[ni];
                }
                out[ti] = mu * scale[ti];
            }
            add(&mut baseline, &out);
            add(&mut d.geo[row.clone()], &out);
            for i in 0..k {
                if let Some(&ch) = channels.get(i) {
                    resp.effect(p, ch, gi, 1.0, &mut s, &mut out);
                } else {
                    let ni = i - channels.len();
                    let a = non_media.expect("n > 0");
                    for ti in 0..t {
                        out[ti] =
                            p.gamma_gn[gi * n + ni] * (a.get(gi, ti, ni) - minimum[ni]) * scale[ti];
                    }
                }
                totals[i] += out.iter().sum::<f64>();
                add(&mut expected, &out);
                add(&mut d.weekly[i * t..(i + 1) * t], &out);
                add(&mut d.geo[row.clone()], &out);
            }
        }
        add(&mut expected, &baseline);
        d.expected.push(expected);
        d.baseline.push(baseline);
        d.totals.push(totals);
    };
    let empty = || Decomposed {
        weekly: vec![0.0; k * t],
        geo: vec![0.0; g * t],
        ..Default::default()
    };
    let parts: Vec<Decomposed> = resp
        .draws
        .par_chunks(64)
        .map(|chunk| {
            let mut d = empty();
            chunk.iter().for_each(|p| one(p, &mut d));
            d
        })
        .collect();
    parts.into_iter().fold(empty(), |mut all, d| {
        all.expected.extend(d.expected);
        all.baseline.extend(d.baseline);
        all.totals.extend(d.totals);
        add(&mut all.weekly, &d.weekly);
        add(&mut all.geo, &d.geo);
        all
    })
}

/// `(実績, 予測)` の組から R²・MAPE・wMAPE を出す。
fn accuracy(scope: &'static str, set: &'static str, pairs: &[(f64, f64)]) -> Fit {
    let n = pairs.len() as f64;
    let sum = |f: &dyn Fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>();
    let mean = sum(&|p| p.0) / n;
    Fit {
        scope,
        set,
        r2: 1.0 - sum(&|p| (p.1 - p.0).powi(2)) / sum(&|p| (p.0 - mean).powi(2)),
        mape: sum(&|p| ((p.0 - p.1) / p.0).abs()) / n,
        wmape: sum(&|p| (p.0 - p.1).abs()) / sum(&|p| p.0),
    }
}

fn fit(actual: &[f64], expected: &[f64], g: usize, t: usize, holdout: Option<&[bool]>) -> Vec<Fit> {
    // 集合の名前と、残すホールドアウトの値（`None` は全部）。
    let sets: &[(&'static str, Option<bool>)] = if holdout.is_some() {
        &[("all", None), ("train", Some(false)), ("test", Some(true))]
    } else {
        &[("all", None)]
    };
    let mut out = vec![];
    for &(set, wanted) in sets {
        let keep = |i: usize| wanted.is_none_or(|w| holdout.is_some_and(|h| h[i] == w));
        let national: Vec<(f64, f64)> = (0..t)
            .filter_map(|ti| {
                let cells: Vec<usize> = (0..g).map(|gi| gi * t + ti).filter(|&i| keep(i)).collect();
                let sum = |v: &[f64]| cells.iter().map(|&i| v[i]).sum::<f64>();
                (!cells.is_empty()).then(|| (sum(actual), sum(expected)))
            })
            .collect();
        out.push(accuracy("national", set, &national));
        if g > 1 {
            let geo: Vec<(f64, f64)> = (0..g * t)
                .filter(|&i| keep(i))
                .map(|i| (actual[i], expected[i]))
                .collect();
            out.push(accuracy("geo", set, &geo));
        }
    }
    out
}

fn mean_of(
    draws: &[&ConstrainedParams],
    n: usize,
    f: impl Fn(&ConstrainedParams, &mut [f64]),
) -> Vec<f64> {
    let (mut sum, mut buf) = (vec![0.0; n], vec![0.0; n]);
    for p in draws {
        f(p, &mut buf);
        add(&mut sum, &buf);
    }
    sum.iter().map(|x| x / draws.len() as f64).collect()
}

/// 投下量の 95% 点まで（少なくとも中央値の 2 倍まで）を 40 等分した、Hill 曲線の横軸。
fn hill_axis(resp: &Response) -> Vec<f64> {
    let a = &resp.scaled.media_scaled;
    let mut top = 2.0_f64;
    for mi in 0..a.shape().2 {
        let mut x: Vec<f64> = a.as_slice()[mi..]
            .iter()
            .step_by(a.shape().2)
            .copied()
            .collect();
        x.retain(|v| *v > 0.0);
        x.sort_by(f64::total_cmp);
        if !x.is_empty() {
            top = top.max(quantile_sorted(&x, 0.95));
        }
    }
    (0..=40).map(|i| top * i as f64 / 40.0).collect()
}

fn describe(
    input: &InputData,
    spec: &ModelSpec,
    knots: usize,
    revenue: bool,
) -> Vec<(String, String)> {
    let count = |label: &str, n: usize| (n > 0).then(|| format!("{label} {n}"));
    let media = [
        count("有料", input.n_media_channels()),
        count("有料（R&F）", input.n_rf_channels()),
        count("オーガニック", input.n_organic_media_channels()),
        count("非メディア施策", input.n_non_media_treatments()),
    ];
    let holdout = spec
        .holdout_mask
        .as_ref()
        .map_or(0, |m| m.iter().filter(|x| **x).count());
    let kpi = match (&input.revenue_per_kpi, revenue) {
        (Some(_), _) => "件数など（1 件あたりの売上で換算）",
        (None, true) => "売上",
        (None, false) => "件数など（売上への換算なし）",
    };
    let controls = if input.control_variables.is_empty() {
        "なし".into()
    } else {
        input.control_variables.join("、")
    };
    let hill = if spec.hill_before_adstock {
        "Hill → アドストック"
    } else {
        "アドストック → Hill"
    };
    let prior = match spec.media_prior_type {
        PriorType::Roi => "ROI",
        PriorType::Coefficient => "係数",
    };
    [
        ("KPI", kpi.to_string()),
        (
            "地域 × 期間",
            format!("{} × {}", input.n_geos(), input.n_times()),
        ),
        (
            "施策",
            media.into_iter().flatten().collect::<Vec<_>>().join("、"),
        ),
        ("統制変数", controls),
        (
            "アドストック",
            format!(
                "{:?}、最大ラグ {}、{hill}",
                spec.adstock_decay_type, spec.max_lag
            ),
        ),
        ("メディアの事前分布", format!("{prior} に設定")),
        (
            "地域ごとの効果の分布",
            format!("{:?}", spec.media_effects_dist),
        ),
        ("時間のノット", format!("{knots} 個")),
        (
            "ホールドアウト",
            if holdout > 0 {
                format!("{holdout} 件")
            } else {
                "なし".into()
            },
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

/// `analysis` は同じ事後サンプルの `analyze_posterior` の結果。
pub fn model_report(
    input: &InputData,
    spec: &ModelSpec,
    chains: &[Vec<ConstrainedParams>],
    population_scaled_controls: Option<&[bool]>,
    analysis: &AnalysisReport,
    context: Context,
) -> Result<ModelReport, AnalysisError> {
    let resp = Response::new(input, spec, chains, population_scaled_controls)?;
    let backend = CpuF64Backend::new(input, spec.clone(), population_scaled_controls)
        .map_err(|e| AnalysisError::InvalidInput(e.to_string()))?;
    let (g, t) = (input.n_geos(), input.n_times());
    let paid: Vec<(Channel, &str)> = resp.paid().collect();
    let mut channels: Vec<Channel> = paid.iter().map(|(c, _)| *c).collect();
    channels.extend((0..input.n_organic_media_channels()).map(Channel::Organic));
    let d = decompose(&resp, &channels, &backend);

    let n_draws = resp.draws.len() as f64;
    let actual: Vec<f64> = (0..g * t)
        .map(|i| input.kpi.get(i / t, i % t) * outcome_per_kpi(input, i / t, i % t))
        .collect();
    let geo_expected: Vec<f64> = d.geo.iter().map(|x| x / n_draws).collect();
    let by_time = |v: &[f64], ti: usize| (0..g).map(|gi| v[gi * t + ti]).sum::<f64>();
    let expected_total: f64 = geo_expected.iter().sum();
    let column = |rows: &[Vec<f64>], i: usize| rows.iter().map(|r| r[i]).collect::<Vec<f64>>();
    let holdout = spec.holdout_mask.as_deref();

    let hill_x = hill_axis(&resp);
    let units = |ch: Channel| -> f64 {
        let lead = input.n_media_times() - t;
        (0..g * t)
            .map(|i| {
                let (gi, ti) = (i / t, i % t + lead);
                match ch {
                    Channel::Media(c) => input.media.get(gi, ti, c),
                    Channel::Rf(c) => {
                        let get = |a: &Option<meridian_data::Array3D>| {
                            a.as_ref().map_or(0.0, |a| a.get(gi, ti, c))
                        };
                        get(&input.reach) * get(&input.frequency)
                    }
                    Channel::Organic(_) => 0.0,
                }
            })
            .sum()
    };
    let prior_roi = |ch: Channel| {
        let dist = match ch {
            Channel::Media(i) if spec.media_prior_type == PriorType::Roi => spec.prior.roi_m.at(i),
            Channel::Rf(i) if spec.rf_prior_type == PriorType::Roi => spec.prior.roi_rf.at(i),
            _ => return None,
        };
        Some((review::quantile(dist, 0.05), review::quantile(dist, 0.95)))
    };
    let cost_per = |spend: f64, samples: &[f64]| {
        Estimate::of(&samples.iter().map(|x| spend / x).collect::<Vec<_>>())
    };

    let names = input
        .organic_media_channels
        .iter()
        .chain(&input.non_media_treatments)
        .map(String::as_str);
    let contributors: Vec<Contributor> = paid
        .iter()
        .map(|(_, n)| *n)
        .chain(names)
        .enumerate()
        .map(|(i, name)| {
            let samples = column(&d.totals, i);
            let incremental = Estimate::of(&samples);
            let paid = paid.get(i).map(|(ch, _)| {
                let m = &analysis.channels[i];
                let mut curve = Curve::default();
                for (mult, o) in CURVE.iter().zip(resp.outcomes(*ch, &CURVE)) {
                    curve.push(mult * m.total_spend, &o);
                }
                let pick = |p: &ConstrainedParams| match *ch {
                    Channel::Rf(i) => (p.alpha_rf[i], p.ec_rf[i], p.slope_rf[i]),
                    Channel::Media(i) | Channel::Organic(i) => {
                        (p.alpha_m[i], p.ec_m[i], p.slope_m[i])
                    }
                };
                Paid {
                    adstock: mean_of(&resp.draws, spec.max_lag + 1, |p, w| {
                        adstock_weights_into(pick(p).0, spec.max_lag, spec.adstock_decay_type, w);
                        let first = w[0];
                        w.iter_mut().for_each(|x| *x /= first);
                    }),
                    // R&F の Hill はフリークエンシーに掛かり、横軸の単位が違うので載せない。
                    hill: if matches!(ch, Channel::Media(_)) {
                        mean_of(&resp.draws, hill_x.len(), |p, y| {
                            let (_, ec, slope) = pick(p);
                            y.iter_mut()
                                .zip(&hill_x)
                                .for_each(|(y, x)| *y = hill_value(*x, ec, slope));
                        })
                    } else {
                        vec![]
                    },
                    spend: m.total_spend,
                    spend_share: m.spend_share,
                    roi: m.roi.into(),
                    mroi: m.mroi.into(),
                    cpik: cost_per(m.total_spend, &samples),
                    media_units: units(*ch),
                    prior_roi: prior_roi(*ch),
                    curve,
                }
            });
            Contributor {
                name: name.into(),
                kind: if paid.is_some() {
                    "paid"
                } else if i < channels.len() {
                    "organic"
                } else {
                    "non_media"
                },
                incremental,
                share: incremental.mean / expected_total,
                weekly: d.weekly[i * t..(i + 1) * t]
                    .iter()
                    .map(|x| x / n_draws)
                    .collect(),
                paid,
            }
        })
        .collect();

    let paid_totals: Vec<f64> = d
        .totals
        .iter()
        .map(|r| r[..paid.len()].iter().sum())
        .collect();
    let baseline_totals: Vec<f64> = d.baseline.iter().map(|r| r.iter().sum()).collect();
    let expected_totals: Vec<f64> = d.expected.iter().map(|r| r.iter().sum()).collect();
    let spend = analysis.total_media_spend;
    let scaled = |v: &[f64], by: f64| Estimate::of(&v.iter().map(|x| x / by).collect::<Vec<_>>());
    let fit = fit(&actual, &geo_expected, g, t, holdout);
    let diag = &analysis.diagnostics;
    let checks = review::run(
        &resp,
        analysis,
        &review::Totals {
            observed: actual.iter().sum(),
            expected: &expected_totals,
            baseline: &baseline_totals,
        },
        &fit,
        context.is_revenue,
    );
    Ok(ModelReport {
        schema_version: 1,
        times: input.times.clone(),
        contributors,
        total: Total {
            observed: actual.iter().sum(),
            expected: expected_total,
            spend,
            incremental: Estimate::of(&paid_totals),
            roi: scaled(&paid_totals, spend),
            cpik: cost_per(spend, &paid_totals),
            baseline_share: scaled(&baseline_totals, expected_total),
        },
        weekly: Weekly {
            actual: (0..t).map(|ti| by_time(&actual, ti)).collect(),
            expected: (0..t)
                .map(|ti| Estimate::of(&column(&d.expected, ti)))
                .collect(),
            baseline: (0..t)
                .map(|ti| d.baseline.iter().map(|r| r[ti]).sum::<f64>() / n_draws)
                .collect(),
            holdout: (0..t)
                .map(|ti| holdout.is_some_and(|h| (0..g).all(|gi| h[gi * t + ti])))
                .collect(),
        },
        fit,
        hill_x,
        diagnostics: Diagnostics {
            n_chains: diag.n_chains,
            n_draws: diag.n_draws_per_chain,
            divergences: diag.total_divergences,
            max_r_hat: diag.max_r_hat,
            min_ess: diag.min_ess_bulk,
            parameters: diag
                .parameters
                .iter()
                .map(|p| Parameter {
                    name: p.name.clone(),
                    r_hat: p.r_hat,
                    ess: p.ess_bulk,
                    mean: p.summary.mean,
                    lo: p.summary.q05,
                    hi: p.summary.q95,
                })
                .collect(),
        },
        checks,
        spec: describe(
            input,
            spec,
            backend.knot_basis().n_knots(),
            context.is_revenue,
        ),
        context,
    })
}
