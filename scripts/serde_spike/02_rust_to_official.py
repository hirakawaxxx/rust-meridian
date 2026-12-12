"""rust-meridian の事後サンプルを本家 Meridian の MmmKernel proto に詰め、本家で読み込めるか試す。

方式: 同じデータ・仕様で本家 Meridian オブジェクトを（学習せずに）作り、
rust の制約パラメータを arviz.InferenceData に組み直して注入し、save_meridian で書き出す。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from common import make_data, official_input_data
from validation import check_mean

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
csv, cfg = make_data(out)

from rust_meridian.data import load as rload
from rust_meridian.model import model as rmodel
from rust_meridian.model import spec as rspec

# --- rust で学習 ---
rin = rload.CsvDataLoader(csv, rload.CoordToColumns(**cfg["coord_to_columns"]),
                          media_to_channel=cfg["media_to_channel"],
                          media_spend_to_channel=cfg["media_spend_to_channel"]).load()
rmmm = rmodel.Meridian(rin, rspec.ModelSpec(max_lag=8))
t0 = time.time()
rmmm.sample_posterior(n_chains=4, n_adapt=500, n_keep=500, seed=1)
print(f"rust fit {time.time()-t0:.1f}s")
raw = json.loads(rmmm.fitted_model.posterior_draws_json())
chains = raw["chains"]
G, M, C = len(raw["geos"]), len(raw["media_channels"]), len(raw["control_variables"])
print("rust keys:", sorted(k for k, v in chains[0][0].items() if v not in ([], None)))

# --- 本家オブジェクト（未学習）---
import arviz as az
import xarray as xr
from meridian.analysis import analyzer
from meridian.model import model, spec
from meridian.schema.serde import meridian_serde

oin = official_input_data(csv, cfg)
mmm = model.Meridian(input_data=oin, model_spec=spec.ModelSpec(max_lag=8))
assert mmm.n_geos == G and mmm.n_media_channels == M and mmm.n_controls == C

def arr(key, shape=None):
    a = np.asarray([[d[key] for d in ch] for ch in chains], dtype=np.float64)
    return a.reshape(a.shape[:2] + shape) if shape else a

n_ch, n_dr = len(chains), len(chains[0])
post = {
    "tau_g": (("chain", "draw", "geo"), arr("tau_g")),
    "knot_values": (("chain", "draw", "knots"), arr("knot_values")),
    "gamma_c": (("chain", "draw", "control_variable"), arr("gamma_c")),
    "xi_c": (("chain", "draw", "control_variable"), arr("xi_c")),
    "gamma_gc": (("chain", "draw", "geo", "control_variable"), arr("gamma_gc", (G, C))),
    "sigma": (("chain", "draw"), arr("sigma")[..., 0]),
}
for k in ["roi_m", "eta_m", "alpha_m", "ec_m", "slope_m", "beta_m"]:
    post[k] = (("chain", "draw", "media_channel"), arr(k))
post["beta_gm"] = (("chain", "draw", "geo", "media_channel"), arr("beta_gm", (G, M)))
# mu_t = knot 重み行列 × knot_values（本家 model_equations と同じ定義）
w = np.asarray(mmm.knot_info.weights)  # (n_knots, n_times)
post["mu_t"] = (("chain", "draw", "time"), np.einsum("cdk,kt->cdt", post["knot_values"][1], w))

coords = dict(mmm.create_inference_data_coords(n_ch, n_dr))
ds = xr.Dataset({k: (d, v) for k, (d, v) in post.items()},
                coords={k: v for k, v in coords.items() if k in {"chain","draw","geo","time","knots","media_channel","control_variable"}})
mmm._inference_data = az.InferenceData(posterior=ds)
mmm._validate_injected_inference_data()

path = os.path.join(out, "rust_fitted.binpb")
meridian_serde.save_meridian(mmm, path)
print("saved", path, os.path.getsize(path), "bytes")

# --- 本家で読み戻して分析 ---
loaded = meridian_serde.load_meridian(path)
an = analyzer.Analyzer(model_context=loaded.model_context, inference_data=loaded.inference_data)
sm = an.summary_metrics(confidence_level=0.9, include_prior=False).sel(distribution="posterior")
rr = {c["channel_name"]: c for c in json.loads(rmmm.fitted_model.analyze_json(0.01))["channels"]}
print("\nchannel   official-on-rust-draws ROI mean [ci]   |   rust analyzer ROI mean [q05,q95]")
for ch in raw["media_channels"]:
    r = sm["roi"].sel(channel=ch)
    off_roi_mean = float(r.sel(metric="mean"))
    rust_roi_mean = rr[ch]["roi"]["mean"]
    check_mean(ch, "roi", off_roi_mean, rust_roi_mean)
    print(
        f"{ch:10s} {off_roi_mean:.6f} [{float(r.sel(metric='ci_lo')):.4f},{float(r.sel(metric='ci_hi')):.4f}]"
        f"   |   {rust_roi_mean:.6f} [{rr[ch]['roi']['q05']:.4f},{rr[ch]['roi']['q95']:.4f}]"
    )
    off_io_mean = float(sm["incremental_outcome"].sel(channel=ch, metric="mean"))
    rust_io_mean = rr[ch]["incremental_outcome"]["mean"]
    check_mean(ch, "incremental_outcome", off_io_mean, rust_io_mean)
    print(f"{'':10s} incr outcome official {off_io_mean:.4f} | rust {rust_io_mean:.4f}")
pa = an.predictive_accuracy()
print("\npredictive_accuracy:\n", pa.to_dataframe().reset_index().to_string())
