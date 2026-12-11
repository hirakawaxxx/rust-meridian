"""rust の学習結果を本家形式で保存し、本家の後処理（review・Summarizer・BudgetOptimizer・EDA）が動くか確かめる。"""
import sys, os, json, time, traceback
sys.path.insert(0, os.path.dirname(__file__))
from common import make_data, official_input_data, rust_to_official

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
csv, cfg = make_data(out, geos=5, times=104, seed=11, n_media=3, n_controls=2)

from rust_meridian.data import load as rload
from rust_meridian.model import model as rmodel, spec as rspec
rin = rload.CsvDataLoader(csv, rload.CoordToColumns(**cfg["coord_to_columns"]),
                          media_to_channel=cfg["media_to_channel"],
                          media_spend_to_channel=cfg["media_spend_to_channel"]).load()
rmmm = rmodel.Meridian(rin, rspec.ModelSpec(max_lag=8))
prior = rmmm.sample_prior(500, seed=3)
t = time.time(); rmmm.sample_posterior(n_chains=4, n_adapt=500, n_keep=500, seed=3)
print(f"rust fit {time.time()-t:.1f}s")

from meridian.model import model, spec
from meridian.schema.serde import meridian_serde
mmm = model.Meridian(input_data=official_input_data(csv, cfg), model_spec=spec.ModelSpec(max_lag=8))
rust_to_official(rmmm, mmm, prior_draws=prior)
path = os.path.join(out, "rust_fitted.binpb")
meridian_serde.save_meridian(mmm, path)
print("saved", os.path.getsize(path), "bytes")
loaded = meridian_serde.load_meridian(path)
print("groups:", loaded.inference_data.groups())

def step(name, fn):
    t = time.time()
    try:
        r = fn()
        print(f"[OK]   {name} ({time.time()-t:.1f}s)" + (f": {r}" if r is not None else ""))
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)

def review():
    s = loaded.review()
    return {"health_score": getattr(s, "health_score", None), "overall": str(getattr(s, "overall_status", ""))[:40],
            "checks": [(type(r).__name__, str(getattr(r, "case", ""))[:40]) for r in getattr(s, "results", [])]}
step("ModelReviewer (loaded.review())", review)

from meridian.analysis import summarizer, optimizer, analyzer
step("Summarizer HTML", lambda: (summarizer.Summarizer(loaded).output_model_results_summary("report.html", out),
                                 os.path.getsize(os.path.join(out, "report.html")))[1])
step("BudgetOptimizer fixed budget", lambda: float(optimizer.BudgetOptimizer(loaded).optimize(fixed_budget=True)
                                                    .optimized_data["incremental_outcome"].sel(metric="mean").sum()))
an = analyzer.Analyzer(model_context=loaded.model_context, inference_data=loaded.inference_data)
step("summary_metrics include_prior=True", lambda: tuple(an.summary_metrics(confidence_level=0.8, include_prior=True).distribution.values))
step("response_curves", lambda: dict(an.response_curves().sizes))
step("expected_vs_actual_data", lambda: dict(an.expected_vs_actual_data().sizes))
step("baseline_summary_metrics", lambda: list(an.baseline_summary_metrics().data_vars)[:4])
step("negative_baseline_probability", lambda: float(an.negative_baseline_probability()))
step("rhat_summary", lambda: an.rhat_summary().shape)
step("EDA outcomes (データのみのチェック)", lambda: type(loaded.eda_outcomes).__name__)
rjson = os.path.join(out, "rust_fitted.json"); rmmm.save_json(rjson)
print("size: rust JSON", os.path.getsize(rjson), "bytes / binpb", os.path.getsize(path), "bytes")
