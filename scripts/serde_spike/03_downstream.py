"""rust の学習結果を本家形式で保存し、本家の後処理（review・Summarizer・BudgetOptimizer・EDA）が動くか確かめる。"""

import os
import sys
import time
from functools import cache

sys.path.insert(0, os.path.dirname(__file__))
from common import make_data, official_input_data, rust_to_official
from validation import run_steps

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
csv, cfg = make_data(out, geos=5, times=104, seed=11, n_media=3, n_controls=2)

from rust_meridian.data import load as rload
from rust_meridian.model import model as rmodel
from rust_meridian.model import spec as rspec

rin = rload.CsvDataLoader(
    csv,
    rload.CoordToColumns(**cfg["coord_to_columns"]),
    media_to_channel=cfg["media_to_channel"],
    media_spend_to_channel=cfg["media_spend_to_channel"],
).load()
rmmm = rmodel.Meridian(rin, rspec.ModelSpec(max_lag=8))
prior = rmmm.sample_prior(500, seed=3)
t = time.time()
rmmm.sample_posterior(n_chains=4, n_adapt=500, n_keep=500, seed=3)
print(f"rust fit {time.time() - t:.1f}s")

from meridian.model import model, spec
from meridian.schema.serde import meridian_serde

mmm = model.Meridian(
    input_data=official_input_data(csv, cfg), model_spec=spec.ModelSpec(max_lag=8)
)
rust_to_official(rmmm, mmm, prior_draws=prior)
path = os.path.join(out, "rust_fitted.binpb")
meridian_serde.save_meridian(mmm, path)
print("saved", os.path.getsize(path), "bytes")
loaded = meridian_serde.load_meridian(path)
print("groups:", loaded.inference_data.groups())


def review():
    s = loaded.review()
    return {
        "health_score": getattr(s, "health_score", None),
        "overall": str(getattr(s, "overall_status", ""))[:40],
        "checks": [
            (type(r).__name__, str(getattr(r, "case", ""))[:40])
            for r in getattr(s, "results", [])
        ],
    }


def write_report():
    from meridian.analysis import summarizer

    summarizer.Summarizer(loaded).output_model_results_summary("report.html", out)
    return os.path.getsize(os.path.join(out, "report.html"))


def optimize_budget():
    from meridian.analysis import optimizer

    result = optimizer.BudgetOptimizer(loaded).optimize(fixed_budget=True)
    return float(result.optimized_data["incremental_outcome"].sel(metric="mean").sum())


@cache
def get_analyzer():
    # 初期化も各ステップ内で行い、失敗しても独立した処理を続ける。
    from meridian.analysis import analyzer

    return analyzer.Analyzer(
        model_context=loaded.model_context, inference_data=loaded.inference_data
    )


def summary_distributions():
    metrics = get_analyzer().summary_metrics(confidence_level=0.8, include_prior=True)
    return tuple(metrics.distribution.values)


code = run_steps(
    [
        ("ModelReviewer (loaded.review())", review),
        ("Summarizer HTML", write_report),
        ("BudgetOptimizer fixed budget", optimize_budget),
        ("summary_metrics include_prior=True", summary_distributions),
        ("response_curves", lambda: dict(get_analyzer().response_curves().sizes)),
        (
            "expected_vs_actual_data",
            lambda: dict(get_analyzer().expected_vs_actual_data().sizes),
        ),
        (
            "baseline_summary_metrics",
            lambda: list(get_analyzer().baseline_summary_metrics().data_vars)[:4],
        ),
        (
            "negative_baseline_probability",
            lambda: float(get_analyzer().negative_baseline_probability()),
        ),
        ("rhat_summary", lambda: get_analyzer().rhat_summary().shape),
        (
            "EDA outcomes (データのみのチェック)",
            lambda: type(loaded.eda_outcomes).__name__,
        ),
    ]
)
rjson = os.path.join(out, "rust_fitted.json")
rmmm.save_json(rjson)
print(
    "size: rust JSON",
    os.path.getsize(rjson),
    "bytes / binpb",
    os.path.getsize(path),
    "bytes",
)
raise SystemExit(code)
