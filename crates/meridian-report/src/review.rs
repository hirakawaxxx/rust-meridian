//! Meridian 2.2.2 の model review（`analysis/review/checks.py`）と同じ項目・閾値の判定。

use meridian_analysis::{AnalysisReport, quantile_sorted};
use meridian_backend::ConstrainedParams;
use meridian_model::{Distribution, PriorDistribution, PriorParam, PriorType};
use serde::Serialize;
use statrs::distribution::{Beta, ContinuousCDF, Gamma, Normal};

use crate::model::Fit;
use crate::response::Response;

const R_HAT: f64 = 1.2;
const NEGATIVE_BASELINE: (f64, f64) = (0.2, 0.8);
const PPP: f64 = 0.05;
const PRIOR_TAIL: (f64, f64) = (0.01, 0.99);
/// 片側の有意水準 5% に当たる標準正規分布の値。
const SHIFT_Z: f64 = 1.6448536269514722;
const ROI_BOUNDS: (f64, f64) = (0.5, 20.0);
/// Meridian の既定の ROI 事前分布の、80% 最高密度区間の幅 ÷ 中央値。
const PRIOR_RELATIVE_WIDTH: f64 = 2.0687;
const CORRELATION: f64 = 0.1;

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub name: &'static str,
    /// `pass` / `review` / `fail`
    pub status: &'static str,
    pub finding: String,
    pub value: String,
}

/// サンプルごとの、全地域・全期間の合計。
pub struct Totals<'a> {
    pub observed: f64,
    pub expected: &'a [f64],
    pub baseline: &'a [f64],
}

fn standard() -> Normal {
    Normal::new(0.0, 1.0).expect("valid")
}

/// 事前分布の分位点。
pub fn quantile(d: Distribution, q: f64) -> f64 {
    let z = |q: f64| standard().inverse_cdf(q);
    match d {
        Distribution::Normal { loc, scale } => loc + scale * z(q),
        Distribution::HalfNormal { scale } => scale * z((1.0 + q) / 2.0),
        Distribution::LogNormal { loc, scale } => (loc + scale * z(q)).exp(),
        Distribution::Uniform { low, high } => low + q * (high - low),
        Distribution::TruncatedNormal {
            loc,
            scale,
            low,
            high,
        } => {
            let cdf = |x: f64| standard().cdf((x - loc) / scale);
            loc + scale * z(cdf(low) + q * (cdf(high) - cdf(low)))
        }
        Distribution::Beta {
            concentration1: a,
            concentration0: b,
        } => Beta::new(a, b).map_or(f64::NAN, |d| d.inverse_cdf(q)),
        Distribution::Gamma {
            concentration,
            rate,
        } => Gamma::new(concentration, rate).map_or(f64::NAN, |d| d.inverse_cdf(q)),
        Distribution::Deterministic { value } => value,
    }
}

fn mean(d: Distribution) -> f64 {
    let pdf = |x: f64| (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    match d {
        Distribution::Normal { loc, .. } => loc,
        Distribution::HalfNormal { scale } => scale * (2.0 / std::f64::consts::PI).sqrt(),
        Distribution::LogNormal { loc, scale } => (loc + scale * scale / 2.0).exp(),
        Distribution::Uniform { low, high } => (low + high) / 2.0,
        Distribution::TruncatedNormal {
            loc,
            scale,
            low,
            high,
        } => {
            let (a, b) = ((low - loc) / scale, (high - loc) / scale);
            loc + scale * (pdf(a) - pdf(b)) / (standard().cdf(b) - standard().cdf(a))
        }
        Distribution::Beta {
            concentration1: a,
            concentration0: b,
        } => a / (a + b),
        Distribution::Gamma {
            concentration,
            rate,
        } => concentration / rate,
        Distribution::Deterministic { value } => value,
    }
}

/// 観測した合計が、事後予測分布の中心からどれだけ外れているかの両側確率。
fn posterior_predictive_p(observed: f64, means: &[f64], stds: &[f64]) -> f64 {
    let n = means.len() as f64;
    let center = means.iter().sum::<f64>() / n;
    let distance = (observed - center).abs();
    let normal = standard();
    let tail = |(m, s): (&f64, &f64)| {
        normal.cdf((center - distance - m) / s) + normal.cdf((m - center - distance) / s)
    };
    means.iter().zip(stds).map(tail).sum::<f64>() / n
}

/// 事後分布の平均・四分位点のどれかが、事前分布の値から有意に動いたか。
///
/// Meridian はブートストラップ（1,000 回）で判定する。ここでは同じ標本分布の正規近似を使うので、
/// 乱数に左右されない。境目に近いチャネルでは判定が Meridian と違うことがある。
fn shifted(samples: &[f64], prior: Distribution) -> bool {
    let n = samples.len() as f64;
    let m = samples.iter().sum::<f64>() / n;
    let sd = (samples.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt();
    if (m - mean(prior)).abs() > SHIFT_Z * sd / n.sqrt() {
        return true;
    }
    [0.25, 0.5, 0.75].into_iter().any(|q| {
        let at = quantile(prior, q);
        let below = samples.iter().filter(|x| **x < at).count() as f64 / n;
        (below - q).abs() > SHIFT_Z * (below * (1.0 - below) / n).sqrt()
    })
}

/// 80% 最高密度区間の幅。
fn hdi_width(sorted: &[f64]) -> f64 {
    let k = (0.8 * sorted.len() as f64).floor() as usize;
    (0..sorted.len() - k)
        .map(|i| sorted[i + k] - sorted[i])
        .fold(f64::INFINITY, f64::min)
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        xy += (a - mx) * (b - my);
        xx += (a - mx).powi(2);
        yy += (b - my).powi(2);
    }
    xy / (xx * yy).sqrt()
}

/// ROI に事前分布を置いたチャネル。
struct RoiChannel<'a> {
    name: &'a str,
    prior: Distribution,
    samples: Vec<f64>,
    mean: f64,
    spend_share: f64,
}

fn roi_channels<'a>(resp: &Response<'a>, analysis: &'a AnalysisReport) -> Vec<RoiChannel<'a>> {
    let (spec, m) = (resp.spec, resp.input.n_media_channels());
    analysis
        .channels
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            type Pick = fn(&ConstrainedParams) -> &[f64];
            let (kind, prior, j, pick): (_, _, _, Pick) = if i < m {
                (spec.media_prior_type, &spec.prior.roi_m, i, |p| &p.roi_m)
            } else {
                (spec.rf_prior_type, &spec.prior.roi_rf, i - m, |p| &p.roi_rf)
            };
            if kind != PriorType::Roi {
                return None;
            }
            let samples: Vec<f64> = resp.draws.iter().map(|p| pick(p)[j]).collect();
            Some(RoiChannel {
                name: &c.channel_name,
                prior: prior.at(j),
                mean: samples.iter().sum::<f64>() / samples.len() as f64,
                samples,
                spend_share: c.spend_share,
            })
        })
        .collect()
}

/// チャネルごとの判定をまとめて 1 件にする。
fn by_channel(
    name: &'static str,
    total: usize,
    flagged: &[&str],
    ok: &str,
    ng: impl Fn(&str) -> String,
) -> Check {
    Check {
        name,
        status: if flagged.is_empty() { "pass" } else { "review" },
        finding: if flagged.is_empty() {
            ok.into()
        } else {
            ng(&flagged.join("、"))
        },
        value: format!("該当 {} / {total} チャネル", flagged.len()),
    }
}

pub fn run(
    resp: &Response,
    analysis: &AnalysisReport,
    totals: &Totals,
    fit: &[Fit],
    is_revenue: bool,
) -> Vec<Check> {
    let d = &analysis.diagnostics;
    let at = d
        .max_r_hat_parameter
        .as_ref()
        .map_or(String::new(), |p| format!("（{p}）"));
    let converged = d.max_r_hat.is_nan() || d.max_r_hat < R_HAT;
    let mut out = vec![Check {
        name: "収束",
        status: if converged { "pass" } else { "fail" },
        finding: if converged {
            format!("全パラメータの R-hat が {R_HAT} 未満")
        } else {
            "学習が収束していません。サンプル数を増やすか、事前分布と多重共線性を見直してください"
                .into()
        },
        value: format!("最大 R-hat {:.3}{at}", d.max_r_hat),
    }];
    if !converged {
        return out; // Meridian もここで打ち切る
    }

    let n = totals.baseline.len() as f64;
    let negative = totals.baseline.iter().filter(|b| **b < 0.0).count() as f64 / n;
    out.push(Check {
        name: "ベースライン",
        status: match negative {
            p if p > NEGATIVE_BASELINE.1 => "fail",
            p if p >= NEGATIVE_BASELINE.0 => "review",
            _ => "pass",
        },
        finding: if negative > NEGATIVE_BASELINE.1 {
            "ベースラインが負になる可能性が高く、施策の効果を過大に見積もっている疑いがあります"
        } else if negative >= NEGATIVE_BASELINE.0 {
            "ベースラインが負になる可能性があります。週次の図で確かめてください"
        } else {
            "ベースラインが負になる確率は低い"
        }
        .into(),
        value: format!("負になる確率 {:.0}%", negative * 100.0),
    });

    let (g, t) = (resp.input.n_geos(), resp.input.n_times());
    let square: Vec<f64> = (0..g)
        .map(|gi| {
            resp.scale_gt[gi * t..(gi + 1) * t]
                .iter()
                .map(|s| s * s)
                .sum()
        })
        .collect();
    let stds: Vec<f64> = resp
        .draws
        .iter()
        .map(|p| {
            let var = |(gi, s): (usize, &f64)| {
                p.sigma[if p.sigma.len() > 1 { gi } else { 0 }].powi(2) * s
            };
            square.iter().enumerate().map(var).sum::<f64>().sqrt()
        })
        .collect();
    let ppp = posterior_predictive_p(totals.observed, totals.expected, &stds);
    out.push(Check {
        name: "ベイズ事後予測 p 値",
        status: if ppp >= PPP { "pass" } else { "fail" },
        finding: if ppp >= PPP {
            "成果の実績合計は、モデルの予測の範囲に収まっている"
        } else {
            "成果の実績合計が、モデルの予測から大きく外れています。データと仕様を見直してください"
        }
        .into(),
        value: format!("p = {ppp:.2}"),
    });

    let national: Vec<&Fit> = fit.iter().filter(|f| f.scope == "national").collect();
    let good = national.iter().all(|f| f.r2 > 0.0);
    out.push(Check {
        name: "適合度",
        status: if good { "pass" } else { "review" },
        finding: if good {
            "R² はどの期間でも正の値"
        } else {
            "R² が 0 以下の期間があります。事前分布とデータが食い違っている可能性があります"
        }
        .into(),
        value: match national[..] {
            [all, train, test] => format!(
                "R² = {:.3}（学習 {:.3}、検証 {:.3}）",
                all.r2, train.r2, test.r2
            ),
            _ => format!("R² = {:.3}", national[0].r2),
        },
    });

    let roi = roi_channels(resp, analysis);
    if roi.is_empty() {
        return out;
    }
    let pick = |f: &dyn Fn(&RoiChannel) -> bool| -> Vec<&str> {
        roi.iter().filter(|c| f(c)).map(|c| c.name).collect()
    };
    let still = pick(&|c| !shifted(&c.samples, c.prior));
    out.push(by_channel(
        "事前・事後の変化",
        roi.len(),
        &still,
        "全チャネルの ROI がデータで更新されている",
        |c| format!("{c} の ROI は事前分布からほとんど動いていません。データからの情報が少ない可能性があります"),
    ));

    let default = PriorDistribution::default();
    let custom = |p: &PriorParam, d: &PriorParam, n: usize| (0..n).any(|i| p.at(i) != d.at(i));
    let (spec, prior) = (resp.spec, &resp.spec.prior);
    if (spec.media_prior_type == PriorType::Roi
        && custom(&prior.roi_m, &default.roi_m, resp.input.n_media_channels()))
        || (spec.rf_prior_type == PriorType::Roi
            && custom(&prior.roi_rf, &default.roi_rf, resp.input.n_rf_channels()))
    {
        let tail = pick(&|c| {
            c.mean < quantile(c.prior, PRIOR_TAIL.0) || c.mean > quantile(c.prior, PRIOR_TAIL.1)
        });
        out.push(by_channel(
            "ROI の一貫性",
            roi.len(),
            &tail,
            "事後の ROI は、設定した事前分布の範囲に収まっている",
            |c| format!("{c} の ROI が、設定した事前分布の端（1% 点・99% 点の外）にあります"),
        ));
    }

    // 以下の 3 件は、Meridian も成果を売上で表せるときだけ判定する。
    if !is_revenue {
        return out;
    }
    let implausible =
        pick(&|c| c.mean * c.spend_share > ROI_BOUNDS.1 || c.mean / c.spend_share < ROI_BOUNDS.0);
    out.push(by_channel(
        "あり得ない ROI",
        roi.len(),
        &implausible,
        "費用の割合に対して極端な ROI はない",
        |c| format!("{c} の ROI が、費用の割合に対して極端です。実験での確認を勧めます"),
    ));
    let wide = pick(&|c| {
        let mut s = c.samples.clone();
        s.sort_by(f64::total_cmp);
        let relative = hdi_width(&s) / quantile_sorted(&s, 0.5).abs();
        relative / PRIOR_RELATIVE_WIDTH * c.spend_share > 1.0
    });
    out.push(by_channel(
        "ROI のばらつき",
        roi.len(),
        &wide,
        "費用の大きいチャネルの ROI は、区間が広すぎない",
        |c| format!("{c} は費用が大きいのに ROI の区間が広い。実験での確認を勧めます"),
    ));
    out.push(bias(resp));
    out
}

/// 統制変数とほとんど相関しないチャネルは、交絡の調整が足りない疑いがある。
fn bias(resp: &Response) -> Check {
    const NAME: &str = "バイアスの可能性";
    let input = resp.input;
    let Some(controls) = &input.controls else {
        return Check {
            name: NAME,
            status: "review",
            finding: "統制変数がありません。需要の変動を施策の効果と取り違える可能性があります"
                .into(),
            value: "—".into(),
        };
    };
    let (g, t) = (input.n_geos(), input.n_times());
    let lead = input.n_media_times() - t;
    let strongest = |x: &dyn Fn(usize, usize) -> f64| {
        let mut top = 0.0_f64;
        for gi in 0..g {
            let xs: Vec<f64> = (0..t).map(|ti| x(gi, ti + lead)).collect();
            for ci in 0..input.n_controls() {
                let ys: Vec<f64> = (0..t).map(|ti| controls.get(gi, ti, ci)).collect();
                top = top.max(correlation(&xs, &ys).abs()); // NaN は無視される
            }
        }
        top
    };
    let mut low: Vec<&str> = vec![];
    for (i, n) in input.media_channels.iter().enumerate() {
        if strongest(&|gi, ti| input.media.get(gi, ti, i)) < CORRELATION {
            low.push(n);
        }
    }
    if let (Some(r), Some(f)) = (&input.reach, &input.frequency) {
        for (i, n) in input.rf_channels.iter().enumerate() {
            if strongest(&|gi, ti| r.get(gi, ti, i) * f.get(gi, ti, i)) < CORRELATION {
                low.push(n);
            }
        }
    }
    by_channel(
        NAME,
        input.n_media_channels() + input.n_rf_channels(),
        &low,
        "全チャネルが、いずれかの統制変数と相関している",
        |c| {
            format!(
                "{c} はどの統制変数ともほとんど相関しません。重要な統制変数が抜けていないか確かめてください"
            )
        },
    )
}
