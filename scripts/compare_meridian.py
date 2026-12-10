#!/usr/bin/env python3
"""rust_meridian と公式 google-meridian の比較実験・疎通確認スクリプト。

使い方:
  # 1) rust_meridian 単体の疎通・ベンチマーク（標準 Python で実行可能）
  python3 scripts/compare_meridian.py

  # 2) 公式 google-meridian が入った環境（例: mmm-studio の uv 環境）で並べて比較
  /path/to/venv/bin/python scripts/compare_meridian.py --with-official
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

OFFICIAL_GEO_ALL_CHANNELS_URL = (
    "https://raw.githubusercontent.com/google/meridian/refs/heads/main/"
    "meridian/data/simulated_data/csv/geo_all_channels.csv"
)


def get_peak_rss_mb() -> float:
    """自プロセスの最大常駐メモリ（Peak RSS）を MiB 単位で返す。"""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def load_rust_meridian():
    """インストール済みまたは target/release/librust_meridian.dylib から rust_meridian を読み込む。"""
    try:
        import rust_meridian  # type: ignore

        return rust_meridian
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "target" / "release" / "librust_meridian.dylib",
        repo_root / "target" / "release" / "librust_meridian.so",
        repo_root / "target" / "debug" / "librust_meridian.dylib",
        repo_root / "target" / "debug" / "librust_meridian.so",
    ]
    lib_path = next((p for p in candidates if p.exists()), None)
    if lib_path is None:
        raise RuntimeError(
            "rust_meridian が見つかりません。先に "
            "`cargo build --release -p meridian-py --features extension-module` を実行してください。"
        )

    # Python の拡張モジュールローダーは .so 拡張子を要求するため、一時ディレクトリにコピーして読み込む
    so_dir = Path(tempfile.mkdtemp(prefix="rust_meridian_so_"))
    so_path = so_dir / "rust_meridian.so"
    shutil.copy2(lib_path, so_path)
    spec = importlib.util.spec_from_file_location("rust_meridian", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rust_meridian"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_rust_benchmark(
    rm,
    csv_path: str,
    data_config_json: str,
    spec_json: str,
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
) -> dict:
    # 1 点対数確率・勾配評価の疎通確認
    dim = rm.model_dim(csv_path, data_config_json, spec_json)
    logp0, grad0 = rm.eval_logp_and_grad(csv_path, data_config_json, [0.0] * dim, spec_json)

    t0 = time.perf_counter()
    fitted = rm.fit_csv(
        csv_path,
        data_config_json,
        spec_json=spec_json,
        chains=chains,
        warmup=warmup,
        draws=draws,
        seed=seed,
    )
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    report = json.loads(fitted.analyze_json(0.01))
    csv_metrics = fitted.channel_metrics_csv(0.01)
    analyze_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    opt = json.loads(fitted.optimize_json(step=0.05))
    opt_sec = time.perf_counter() - t2

    return {
        "dim": dim,
        "logp_at_zero": logp0,
        "grad_norm_at_zero": sum(g * g for g in grad0) ** 0.5,
        "fit_sec": fit_sec,
        "analyze_sec": analyze_sec,
        "optimize_sec": opt_sec,
        "report": report,
        "channel_metrics_csv": csv_metrics,
        "optimization": opt,
    }


def run_official_meridian(
    csv_path: str,
    data_config: dict,
    max_lag: int,
    n_knots: int,
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
) -> dict:
    import datetime
    import pandas as pd
    from meridian.analysis import analyzer, optimizer
    from meridian.data import load
    from meridian.model import model, spec

    df = pd.read_csv(csv_path)
    # 公式 Meridian の DataFrameDataLoader は YYYY-MM-DD 形式の日付を要求するため、
    # t_0000 形式の連番を週次日付へ変換する（すでに YYYY-MM-DD ならそのまま利用）
    unique_times = sorted(df["time"].astype(str).unique())
    if unique_times and unique_times[0].startswith("t_"):
        base_date = datetime.date(2024, 1, 1)
        time_map = {
            t_str: (base_date + datetime.timedelta(days=7 * i)).isoformat()
            for i, t_str in enumerate(unique_times)
        }
        df["time"] = df["time"].map(time_map)

    raw_cols = data_config["coord_to_columns"]
    cols = {
        k: v
        for k, v in raw_cols.items()
        if v is not None and (not isinstance(v, list) or len(v) > 0)
    }
    kpi_type = "non_revenue" if cols.get("revenue_per_kpi") else "revenue"
    loader_kwargs = {
        "df": df,
        "coord_to_columns": load.CoordToColumns(**cols),
        "kpi_type": kpi_type,
        "media_to_channel": data_config["media_to_channel"],
        "media_spend_to_channel": data_config["media_spend_to_channel"],
    }
    if data_config.get("reach_to_channel"):
        loader_kwargs["reach_to_channel"] = data_config["reach_to_channel"]
        loader_kwargs["frequency_to_channel"] = data_config["frequency_to_channel"]
        loader_kwargs["rf_spend_to_channel"] = data_config["rf_spend_to_channel"]

    loader = load.DataFrameDataLoader(**loader_kwargs)
    input_data = loader.load()
    model_spec = spec.ModelSpec(max_lag=max_lag, knots=n_knots)

    t0 = time.perf_counter()
    mmm = model.Meridian(input_data=input_data, model_spec=model_spec)
    mmm.sample_posterior(
        n_chains=chains,
        n_adapt=warmup,
        n_burnin=0,
        n_keep=draws,
        seed=seed,
    )
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    ds = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    ).summary_metrics(confidence_level=0.9, include_prior=False)
    post = ds.sel(distribution="posterior")
    channels = {}
    for ch in post.channel.values:
        c = post.sel(channel=ch)
        channels[str(ch)] = {
            "roi_mean": float(c["roi"].sel(metric="mean")),
            "roi_ci_lo": float(c["roi"].sel(metric="ci_lo")),
            "roi_ci_hi": float(c["roi"].sel(metric="ci_hi")),
        }
    analyze_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    opt_results = optimizer.BudgetOptimizer(mmm).optimize(fixed_budget=True)
    opt_sec = time.perf_counter() - t2
    opt_outcome = float(
        opt_results.optimized_data["incremental_outcome"].sel(metric="mean").sum()
    )

    return {
        "fit_sec": fit_sec,
        "analyze_sec": analyze_sec,
        "optimize_sec": opt_sec,
        "channels": channels,
        "optimal_total_outcome": opt_outcome,
    }


def run_in_subprocess(worker_kind: str, payload: dict, tmp_dir: str) -> dict:
    """独立した子プロセスでベンチマークを実行し、分離された Peak RSS を含む結果 dict を返す。"""
    payload_path = os.path.join(tmp_dir, f"payload_{worker_kind}.json")
    result_path = os.path.join(tmp_dir, f"result_{worker_kind}.json")
    Path(payload_path).write_text(json.dumps(payload))

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        worker_kind,
        "--payload-json",
        payload_path,
        "--result-json",
        result_path,
    ]
    subprocess.run(cmd, check=True)
    return json.loads(Path(result_path).read_text())


def run_worker(worker_kind: str, payload_path: str, result_path: str) -> None:
    payload = json.loads(Path(payload_path).read_text())
    if worker_kind == "rust":
        rm = load_rust_meridian()
        res = run_rust_benchmark(
            rm,
            payload["csv_path"],
            payload["data_config_json"],
            payload["spec_json"],
            payload["chains"],
            payload["warmup"],
            payload["draws"],
            payload["seed"],
        )
    elif worker_kind == "official":
        res = run_official_meridian(
            payload["csv_path"],
            payload["data_config"],
            payload["max_lag"],
            payload["knots"],
            payload["chains"],
            payload["warmup"],
            payload["draws"],
            payload["seed"],
        )
    else:
        raise ValueError(f"Unknown worker kind: {worker_kind}")

    res["peak_rss_mb"] = get_peak_rss_mb()
    Path(result_path).write_text(json.dumps(res))


def prepare_official_geo_all_channels(tmp_dir: str) -> tuple[str, dict, dict]:
    """Google Meridian 公式サンプル geo_all_channels.csv を取得し、data_config を返す。"""
    csv_path = os.path.join(tmp_dir, "geo_all_channels.csv")
    urllib.request.urlretrieve(OFFICIAL_GEO_ALL_CHANNELS_URL, csv_path)
    data_config = {
        "coord_to_columns": {
            "geo": "geo",
            "time": "time",
            "kpi": "conversions",
            "population": "population",
            "revenue_per_kpi": "revenue_per_conversion",
            "media": [f"Channel{i}_impression" for i in range(5)],
            "media_spend": [f"Channel{i}_spend" for i in range(5)],
            "controls": ["competitor_sales_control", "sentiment_score_control"],
            "organic_media": ["Organic_channel0_impression"],
            "non_media_treatments": ["Promo"],
        },
        "media_to_channel": {f"Channel{i}_impression": f"Channel{i}" for i in range(5)},
        "media_spend_to_channel": {f"Channel{i}_spend": f"Channel{i}" for i in range(5)},
    }
    meta = {"geos": 40, "times": 156, "true_roi_m": []}
    return csv_path, data_config, meta


def run_one_case(
    rm,
    case_cfg: dict,
    seed: int,
    with_official: bool,
) -> dict:
    name = case_cfg["name"]
    max_lag = case_cfg["max_lag"]
    knots = case_cfg["knots"]
    chains = case_cfg["chains"]
    warmup = case_cfg["warmup"]
    draws = case_cfg["draws"]

    with tempfile.TemporaryDirectory(prefix=f"meridian_cmp_{name}_") as tmp:
        if case_cfg.get("official_dataset"):
            csv_path, data_config, ds_meta = prepare_official_geo_all_channels(tmp)
            data_config_json = json.dumps(data_config)
            geos = ds_meta["geos"]
            times = ds_meta["times"]
            true_roi_m = ds_meta["true_roi_m"]
        else:
            geos = case_cfg["geos"]
            times = case_cfg["times"]
            csv_path = os.path.join(tmp, "sample.csv")
            cfg_path = os.path.join(tmp, "data_config.json")
            truth = json.loads(
                rm.generate_sample_csv(
                    csv_path,
                    cfg_path,
                    geos,
                    times,
                    seed,
                    case_cfg.get("n_media", 2),
                    case_cfg.get("n_controls", 1),
                    case_cfg.get("n_rf", 0),
                    case_cfg.get("n_organic", 0),
                    case_cfg.get("n_non_media", 0),
                )
            )
            data_config_json = Path(cfg_path).read_text()
            data_config = json.loads(data_config_json)
            true_roi_m = truth["true_roi_m"]

        spec_json = json.dumps(
            {
                "model_spec_kwargs": {
                    "max_lag": max_lag,
                    "knots": knots,
                    "media_effects_dist": "log_normal",
                }
            }
        )

        rust_res = run_in_subprocess(
            "rust",
            {
                "csv_path": csv_path,
                "data_config_json": data_config_json,
                "spec_json": spec_json,
                "chains": chains,
                "warmup": warmup,
                "draws": draws,
                "seed": seed,
            },
            tmp,
        )
        diag = rust_res["report"]["diagnostics"]
        rust_total = rust_res["fit_sec"] + rust_res["analyze_sec"] + rust_res["optimize_sec"]

        row = {
            "case": name,
            "geos": geos,
            "times": times,
            "n_obs": geos * times,
            "knots": knots,
            "max_lag": max_lag,
            "chains": chains,
            "warmup": warmup,
            "draws": draws,
            "total_posterior_draws": chains * draws,
            "dim": rust_res["dim"],
            "rust_fit_sec": round(rust_res["fit_sec"], 4),
            "rust_analyze_sec": round(rust_res["analyze_sec"], 4),
            "rust_optimize_sec": round(rust_res["optimize_sec"], 4),
            "rust_total_sec": round(rust_total, 4),
            "rust_peak_mb": round(rust_res["peak_rss_mb"], 1),
            "rust_max_r_hat": round(diag["max_r_hat"], 4),
            "rust_min_ess": round(diag["min_ess_bulk"], 1),
            "rust_divergences": diag["total_divergences"],
            "rust_optimal_outcome": round(rust_res["optimization"]["optimal_total_outcome"], 4),
            "true_roi_m": true_roi_m,
            "rust_channels": {
                ch["channel_name"]: {
                    "roi_mean": round(ch["roi"]["mean"], 4),
                    "roi_q05": round(ch["roi"]["q05"], 4),
                    "roi_q95": round(ch["roi"]["q95"], 4),
                    "mroi_mean": round(ch["mroi"]["mean"], 4),
                }
                for ch in rust_res["report"]["channels"]
            },
        }

        print(f"\n=== Case: {name} ({geos} geos x {times}w, {chains}x({warmup}+{draws}), dim={rust_res['dim']}) ===")
        print(
            f"  rust    : fit={rust_res['fit_sec']:.2f}s, analyze={rust_res['analyze_sec']:.3f}s, "
            f"optimize={rust_res['optimize_sec']:.3f}s, total={rust_total:.2f}s, "
            f"peak_mem={row['rust_peak_mb']:.1f}MB "
            f"(R-hat={diag['max_r_hat']:.4f}, div={diag['total_divergences']})"
        )

        if with_official:
            off_res = run_in_subprocess(
                "official",
                {
                    "csv_path": csv_path,
                    "data_config": data_config,
                    "max_lag": max_lag,
                    "knots": knots,
                    "chains": chains,
                    "warmup": warmup,
                    "draws": draws,
                    "seed": seed,
                },
                tmp,
            )
            off_total = off_res["fit_sec"] + off_res["analyze_sec"] + off_res["optimize_sec"]
            row.update(
                {
                    "official_fit_sec": round(off_res["fit_sec"], 4),
                    "official_analyze_sec": round(off_res["analyze_sec"], 4),
                    "official_optimize_sec": round(off_res["optimize_sec"], 4),
                    "official_total_sec": round(off_total, 4),
                    "official_peak_mb": round(off_res["peak_rss_mb"], 1),
                    "speedup_fit": round(off_res["fit_sec"] / max(rust_res["fit_sec"], 1e-6), 2),
                    "speedup_analyze": round(
                        off_res["analyze_sec"] / max(rust_res["analyze_sec"], 1e-6), 2
                    ),
                    "speedup_optimize": round(
                        off_res["optimize_sec"] / max(rust_res["optimize_sec"], 1e-6), 2
                    ),
                    "speedup_total": round(off_total / max(rust_total, 1e-6), 2),
                    "memory_ratio": round(
                        off_res["peak_rss_mb"] / max(rust_res["peak_rss_mb"], 1e-6), 2
                    ),
                    "official_optimal_outcome": round(off_res["optimal_total_outcome"], 4),
                    "official_channels": off_res["channels"],
                }
            )
            print(
                f"  official: fit={off_res['fit_sec']:.2f}s ({row['speedup_fit']:.1f}x), "
                f"analyze={off_res['analyze_sec']:.2f}s ({row['speedup_analyze']:.1f}x), "
                f"optimize={off_res['optimize_sec']:.2f}s ({row['speedup_optimize']:.1f}x), "
                f"total={off_total:.2f}s ({row['speedup_total']:.1f}x), "
                f"peak_mem={row['official_peak_mb']:.1f}MB ({row['memory_ratio']:.1f}x)"
            )
            for ch_name, rm_ch in row["rust_channels"].items():
                off_ch = off_res["channels"].get(ch_name, {})
                print(
                    f"    {ch_name}: rust={rm_ch['roi_mean']:.4f} [{rm_ch['roi_q05']:.4f}, {rm_ch['roi_q95']:.4f}] "
                    f"vs official={off_ch.get('roi_mean', float('nan')):.4f} "
                    f"[{off_ch.get('roi_ci_lo', float('nan')):.4f}, {off_ch.get('roi_ci_hi', float('nan')):.4f}]"
                )

        return row


def aggregate_repeats(trial_rows: list[dict]) -> dict:
    """複数回実行の結果から中央値（および min/max）を集計して 1 行にまとめる。"""
    if len(trial_rows) == 1:
        row = dict(trial_rows[0])
        row["repeats"] = 1
        return row

    base = dict(trial_rows[0])
    base["repeats"] = len(trial_rows)
    numeric_keys = [
        "rust_fit_sec",
        "rust_analyze_sec",
        "rust_optimize_sec",
        "rust_total_sec",
        "rust_peak_mb",
        "rust_max_r_hat",
        "rust_min_ess",
        "official_fit_sec",
        "official_analyze_sec",
        "official_optimize_sec",
        "official_total_sec",
        "official_peak_mb",
        "speedup_fit",
        "speedup_analyze",
        "speedup_optimize",
        "speedup_total",
        "memory_ratio",
    ]
    for k in numeric_keys:
        vals = [r[k] for r in trial_rows if k in r]
        if vals:
            base[k] = round(statistics.median(vals), 4)
            if k in ("rust_total_sec", "official_total_sec"):
                base[f"{k}_min"] = round(min(vals), 4)
                base[f"{k}_max"] = round(max(vals), 4)
    base["rust_divergences"] = int(statistics.median([r["rust_divergences"] for r in trial_rows]))
    return base


def write_csv(rows: list[dict], path: Path) -> None:
    import csv

    fields = [
        "case",
        "geos",
        "times",
        "n_obs",
        "knots",
        "chains",
        "warmup",
        "draws",
        "total_posterior_draws",
        "dim",
        "rust_fit_sec",
        "rust_analyze_sec",
        "rust_optimize_sec",
        "rust_total_sec",
        "rust_peak_mb",
        "rust_max_r_hat",
        "rust_min_ess",
        "rust_divergences",
        "official_fit_sec",
        "official_analyze_sec",
        "official_optimize_sec",
        "official_total_sec",
        "official_peak_mb",
        "speedup_fit",
        "speedup_analyze",
        "speedup_optimize",
        "speedup_total",
        "memory_ratio",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def collect_env_metadata() -> dict:
    """実行環境の CPU・OS・Git コミット情報を収集する。"""
    cpu_model = platform.processor() or "unknown"
    if platform.system() == "Linux" and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    elif platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                cpu_model = out
        except Exception:
            pass

    git_sha = os.environ.get("GITHUB_SHA", "")
    if not git_sha:
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], text=True
            ).strip()
        except Exception:
            git_sha = "unknown"
    else:
        git_sha = git_sha[:7]

    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "git_sha": git_sha,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count() or 0,
        "python": platform.python_version(),
    }


def write_markdown_summary(rows: list[dict], meta: dict, path: Path) -> None:
    """GitHub Actions Job Summary 向けの Markdown レポートを書き出す。"""
    has_official = any("official_total_sec" in r for r in rows)
    lines = [
        "## rust-meridian CPU Benchmark Summary",
        "",
        f"- **Date**: {meta['timestamp_utc']}",
        f"- **Commit**: `{meta['git_sha']}`",
        f"- **CPU**: {meta['cpu_model']} ({meta['cpu_count']} logical CPUs)",
        f"- **OS**: {meta['os']} / Python {meta['python']}",
        "",
    ]

    if has_official:
        lines.extend(
            [
                "| Case | Size (G×T, dim) | Draws | Rust Total | Official Total | Total Speedup | Rust Peak Mem | Official Peak Mem | Mem Ratio | Max R-hat | Div |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows:
            lines.append(
                f"| `{r['case']}` | {r['geos']}×{r['times']} ({r['dim']}d) | "
                f"{r['chains']}×({r['warmup']}+{r['draws']}) | "
                f"{r['rust_total_sec']:.2f}s | {r.get('official_total_sec', 0.0):.2f}s | "
                f"**{r.get('speedup_total', 0.0):.1f}x** | "
                f"{r.get('rust_peak_mb', 0.0):.1f} MB | {r.get('official_peak_mb', 0.0):.1f} MB | "
                f"**{r.get('memory_ratio', 0.0):.1f}x** | "
                f"{r['rust_max_r_hat']:.4f} | {r['rust_divergences']} |"
            )
    else:
        lines.extend(
            [
                "| Case | Size (G×T, dim) | Draws | Fit | Analyze | Optimize | Total | Peak Mem | Max R-hat | Min ESS | Div |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows:
            lines.append(
                f"| `{r['case']}` | {r['geos']}×{r['times']} ({r['dim']}d) | "
                f"{r['chains']}×({r['warmup']}+{r['draws']}) | "
                f"{r['rust_fit_sec']:.2f}s | {r['rust_analyze_sec']:.3f}s | "
                f"{r['rust_optimize_sec']:.3f}s | **{r['rust_total_sec']:.2f}s** | "
                f"{r.get('rust_peak_mb', 0.0):.1f} MB | "
                f"{r['rust_max_r_hat']:.4f} | {r['rust_min_ess']:.0f} | {r['rust_divergences']} |"
            )

    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="rust_meridian 疎通・比較ベンチマーク")
    parser.add_argument("--geos", type=int, default=4)
    parser.add_argument("--times", type=int, default=40)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--max-lag", type=int, default=4)
    parser.add_argument("--knots", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1, help="各ケースの繰り返し実行回数（中央値集計）")
    parser.add_argument(
        "--vary-seed",
        action="store_true",
        help="--repeats > 1 のとき各回で seed + i を使用",
    )
    parser.add_argument("--with-official", action="store_true")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="スイートケース（small/medium/large/full_3y/full_4y/official_geo_all）を実行",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help="--suite 時に実行するケースをカンマ区切りで指定（例: small,full_3y,official_geo_all）",
    )
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--out-csv", type=str, default=None)
    parser.add_argument("--out-md", type=str, default=None)
    parser.add_argument("--worker", choices=["rust", "official"], default=None)
    parser.add_argument("--payload-json", type=str, default=None)
    parser.add_argument("--result-json", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        assert args.payload_json and args.result_json
        run_worker(args.worker, args.payload_json, args.result_json)
        return

    rm = load_rust_meridian()

    if args.suite:
        all_cases = [
            {
                "name": "small",
                "geos": 4,
                "times": 52,
                "max_lag": 4,
                "knots": 6,
                "chains": 4,
                "warmup": 500,
                "draws": 500,
                "n_media": 2,
                "n_controls": 1,
            },
            {
                "name": "medium",
                "geos": 10,
                "times": 104,
                "max_lag": 4,
                "knots": 12,
                "chains": 4,
                "warmup": 1000,
                "draws": 1000,
                "n_media": 2,
                "n_controls": 1,
            },
            {
                "name": "large",
                "geos": 25,
                "times": 104,
                "max_lag": 4,
                "knots": 20,
                "chains": 4,
                "warmup": 1000,
                "draws": 1000,
                "n_media": 2,
                "n_controls": 1,
            },
            {
                "name": "full_3y",
                "geos": 25,
                "times": 156,
                "max_lag": 8,
                "knots": 30,
                "chains": 4,
                "warmup": 500,
                "draws": 500,
                "n_media": 5,
                "n_controls": 2,
                "n_rf": 2,
                "n_organic": 1,
                "n_non_media": 2,
            },
            {
                "name": "full_4y",
                "geos": 25,
                "times": 208,
                "max_lag": 8,
                "knots": 40,
                "chains": 4,
                "warmup": 500,
                "draws": 500,
                "n_media": 5,
                "n_controls": 2,
                "n_rf": 2,
                "n_organic": 1,
                "n_non_media": 2,
            },
            {
                "name": "official_geo_all",
                "official_dataset": True,
                "max_lag": 8,
                "knots": 30,
                "chains": 4,
                "warmup": 500,
                "draws": 500,
            },
        ]
        if args.cases:
            selected = [c.strip() for c in args.cases.split(",") if c.strip()]
            case_map = {c["name"]: c for c in all_cases}
            cases = [case_map[s] for s in selected if s in case_map]
            if not cases:
                raise SystemExit(f"無効な --cases 指定です: {args.cases}")
        else:
            cases = all_cases[:3]
    else:
        cases = [
            {
                "name": "single",
                "geos": args.geos,
                "times": args.times,
                "max_lag": args.max_lag,
                "knots": args.knots,
                "chains": args.chains,
                "warmup": args.warmup,
                "draws": args.draws,
                "n_media": 2,
                "n_controls": 1,
            }
        ]

    meta = collect_env_metadata()
    rows = []
    for case_cfg in cases:
        trials = []
        for rep in range(max(1, args.repeats)):
            rep_seed = args.seed + rep if args.vary_seed else args.seed
            trials.append(run_one_case(rm, case_cfg, rep_seed, args.with_official))
        rows.append(aggregate_repeats(trials))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        print(f"\nSaved JSON: {out_p}")
    if args.out_csv:
        out_c = Path(args.out_csv)
        write_csv(rows, out_c)
        print(f"Saved CSV : {out_c}")
    if args.out_md:
        out_m = Path(args.out_md)
        write_markdown_summary(rows, meta, out_m)
        print(f"Saved MD  : {out_m}")


if __name__ == "__main__":
    main()
