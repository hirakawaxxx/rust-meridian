"""本家 Meridian 形式（MmmKernel proto）互換性検証の共通処理。"""
from __future__ import annotations

import datetime
import json
import os

os.environ.setdefault("MERIDIAN_BACKEND", "jax")


def make_data(out_dir: str, geos=4, times=52, seed=7, n_media=2, n_controls=1):
    import rust_meridian

    csv = os.path.join(out_dir, "data.csv")
    cfg = os.path.join(out_dir, "data_config.json")
    rust_meridian.generate_sample_csv(csv, cfg, geos=geos, times=times, seed=seed,
                                      n_media=n_media, n_controls=n_controls)
    with open(cfg) as f:
        return csv, json.load(f)


def official_input_data(csv_path: str, data_config: dict):
    import pandas as pd
    from meridian.data import load

    df = pd.read_csv(csv_path)
    uts = sorted(df["time"].astype(str).unique())
    if uts and uts[0].startswith("t_"):
        base = datetime.date(2024, 1, 1)
        m = {t: (base + datetime.timedelta(days=7 * i)).isoformat() for i, t in enumerate(uts)}
        df["time"] = df["time"].map(m)
    cols = {k: v for k, v in data_config["coord_to_columns"].items()
            if v is not None and (not isinstance(v, list) or len(v) > 0)}
    kpi_type = "non_revenue" if cols.get("revenue_per_kpi") else "revenue"
    kw = dict(df=df, coord_to_columns=load.CoordToColumns(**cols), kpi_type=kpi_type,
              media_to_channel=data_config["media_to_channel"],
              media_spend_to_channel=data_config["media_spend_to_channel"])
    return load.DataFrameDataLoader(**kw).load()


# 本スパイクで対応するのは paid media + controls の geo モデルのみ。
_MEDIA_KEYS = ["roi_m", "eta_m", "alpha_m", "ec_m", "slope_m", "beta_m"]


def draws_to_dataset(draw_chains, official_mmm):
    """rust の制約パラメータ（chain × draw の dict）を本家の posterior/prior 形式の xarray.Dataset にする。"""
    import numpy as np
    import xarray as xr

    G, M, C = official_mmm.n_geos, official_mmm.n_media_channels, official_mmm.n_controls

    def arr(key, shape=None):
        a = np.asarray([[d[key] for d in ch] for ch in draw_chains], dtype=np.float64)
        return a.reshape(a.shape[:2] + shape) if shape else a

    v = {
        "tau_g": (("chain", "draw", "geo"), arr("tau_g")),
        "knot_values": (("chain", "draw", "knots"), arr("knot_values")),
        "gamma_c": (("chain", "draw", "control_variable"), arr("gamma_c")),
        "xi_c": (("chain", "draw", "control_variable"), arr("xi_c")),
        "gamma_gc": (("chain", "draw", "geo", "control_variable"), arr("gamma_gc", (G, C))),
        "sigma": (("chain", "draw"), arr("sigma")[..., 0]),
        "beta_gm": (("chain", "draw", "geo", "media_channel"), arr("beta_gm", (G, M))),
    }
    for k in _MEDIA_KEYS:
        v[k] = (("chain", "draw", "media_channel"), arr(k))
    w = np.asarray(official_mmm.knot_info.weights)  # (n_knots, n_times)
    v["mu_t"] = (("chain", "draw", "time"), np.einsum("cdk,kt->cdt", v["knot_values"][1], w))

    n_ch, n_dr = len(draw_chains), len(draw_chains[0])
    coords = official_mmm.model_context.create_inference_data_coords(n_ch, n_dr)
    keep = {"chain", "draw", "geo", "time", "knots", "media_channel", "control_variable"}
    return xr.Dataset({k: (d, a) for k, (d, a) in v.items()},
                      coords={k: c for k, c in dict(coords).items() if k in keep})


def rust_to_official(rust_mmm, official_mmm, prior_draws=None):
    """rust で学習した Meridian の事後（と事前）を、未学習の本家 Meridian に注入する。"""
    import json
    import arviz as az

    raw = json.loads(rust_mmm.fitted_model.posterior_draws_json())
    groups = {"posterior": draws_to_dataset(raw["chains"], official_mmm)}
    if prior_draws:
        groups["prior"] = draws_to_dataset([prior_draws], official_mmm)
    official_mmm._inference_data = az.InferenceData(**groups)
    official_mmm._validate_injected_inference_data()
    return official_mmm
