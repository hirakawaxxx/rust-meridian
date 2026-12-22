//! 1 サンプルぶんのチャネル効果。週次の分解と応答曲線が同じ計算を使う。

use meridian_analysis::AnalysisError;
use meridian_backend::ConstrainedParams;
use meridian_data::{Array3D, InputData, ScaledInputData};
use meridian_model::{ModelSpec, adstock_weights_into, apply_adstock_1d_values_into, hill_value};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Channel {
    Media(usize),
    Rf(usize),
    Organic(usize),
}

pub struct Response<'a> {
    pub input: &'a InputData,
    pub spec: &'a ModelSpec,
    pub scaled: ScaledInputData,
    pub draws: Vec<&'a ConstrainedParams>,
    /// スケール後の KPI 1 単位あたりの成果（地域 × 期間）。
    pub scale_gt: Vec<f64>,
}

#[derive(Default)]
pub struct Scratch {
    weights: Vec<f64>,
    x: Vec<f64>,
}

pub fn outcome_per_kpi(input: &InputData, g: usize, t: usize) -> f64 {
    input.revenue_per_kpi.as_ref().map_or(1.0, |r| r.get(g, t))
}

impl<'a> Response<'a> {
    pub fn new(
        input: &'a InputData,
        spec: &'a ModelSpec,
        chains: &'a [Vec<ConstrainedParams>],
        population_scaled_controls: Option<&[bool]>,
    ) -> Result<Self, AnalysisError> {
        let scaled = ScaledInputData::from_input(input, population_scaled_controls)
            .map_err(|e| AnalysisError::InvalidInput(e.to_string()))?;
        let draws: Vec<_> = chains.iter().flatten().collect();
        if draws.is_empty() {
            return Err(AnalysisError::InvalidInput("事後サンプルが空です".into()));
        }
        let t = input.n_times();
        let std = scaled.kpi_transformer.std;
        let scale_gt = (0..input.n_geos() * t)
            .map(|i| outcome_per_kpi(input, i / t, i % t) * input.population[i / t] * std)
            .collect();
        Ok(Response {
            input,
            spec,
            scaled,
            draws,
            scale_gt,
        })
    }

    /// 地域 `gi` の各期間の効果（成果の単位）を `out`（長さ `T`）に書く。
    /// `mult` は投下量の倍率（R&F ではリーチの倍率）。
    pub fn effect(
        &self,
        p: &ConstrainedParams,
        ch: Channel,
        gi: usize,
        mult: f64,
        s: &mut Scratch,
        out: &mut [f64],
    ) {
        let (spec, t) = (self.spec, self.input.n_times());
        let (alpha, ec, slope, beta) = match ch {
            Channel::Media(i) => (
                p.alpha_m[i],
                p.ec_m[i],
                p.slope_m[i],
                p.beta_gm[gi * p.alpha_m.len() + i],
            ),
            Channel::Rf(i) => (
                p.alpha_rf[i],
                p.ec_rf[i],
                p.slope_rf[i],
                p.beta_grf[gi * p.alpha_rf.len() + i],
            ),
            Channel::Organic(i) => (
                p.alpha_om[i],
                p.ec_om[i],
                p.slope_om[i],
                p.beta_gom[gi * p.alpha_om.len() + i],
            ),
        };
        let fill = |x: &mut Vec<f64>, a: &Option<Array3D>, i: usize| {
            let a = a.as_ref().expect("the channel has data");
            x.extend((0..a.shape().1).map(|ti| a.get(gi, ti, i) * mult));
        };
        s.x.clear();
        match ch {
            Channel::Media(i) => {
                let a = &self.scaled.media_scaled;
                s.x.extend((0..a.shape().1).map(|ti| a.get(gi, ti, i) * mult));
            }
            Channel::Rf(i) => fill(&mut s.x, &self.scaled.reach_scaled, i),
            Channel::Organic(i) => fill(&mut s.x, &self.scaled.organic_media_scaled, i),
        }
        // Hill を掛ける場所: R&F はフリークエンシーに、ほかは仕様に従ってアドストックの前か後。
        let after = match ch {
            Channel::Rf(i) => {
                let f = self.input.frequency.as_ref().expect("the channel has data");
                for (ti, x) in s.x.iter_mut().enumerate() {
                    *x *= hill_value(f.get(gi, ti, i), ec, slope);
                }
                false
            }
            _ if spec.hill_before_adstock => {
                s.x.iter_mut().for_each(|x| *x = hill_value(*x, ec, slope));
                false
            }
            _ => true,
        };
        s.weights.resize(spec.max_lag + 1, 0.0);
        adstock_weights_into(alpha, spec.max_lag, spec.adstock_decay_type, &mut s.weights);
        apply_adstock_1d_values_into(&s.x, t, &s.weights, spec.max_lag, out);
        for (ti, o) in out[..t].iter_mut().enumerate() {
            let h = if after { hill_value(*o, ec, slope) } else { *o };
            *o = beta * self.scale_gt[gi * t + ti] * h;
        }
    }

    /// `[倍率][サンプル]` の、全地域・全期間の増分成果。
    pub fn outcomes(&self, ch: Channel, mults: &[f64]) -> Vec<Vec<f64>> {
        mults
            .iter()
            .map(|&mult| {
                self.draws
                    .par_iter()
                    .map_init(
                        || (Scratch::default(), vec![0.0; self.input.n_times()]),
                        |(s, out), p| {
                            (0..self.input.n_geos())
                                .map(|gi| {
                                    self.effect(p, ch, gi, mult, s, out);
                                    out.iter().sum::<f64>()
                                })
                                .sum()
                        },
                    )
                    .collect()
            })
            .collect()
    }

    pub fn paid(&self) -> impl Iterator<Item = (Channel, &str)> {
        let media = self.input.media_channels.iter().enumerate();
        let rf = self.input.rf_channels.iter().enumerate();
        media
            .map(|(i, n)| (Channel::Media(i), n.as_str()))
            .chain(rf.map(|(i, n)| (Channel::Rf(i), n.as_str())))
    }
}
