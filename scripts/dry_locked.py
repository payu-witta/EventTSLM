import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from surprise import locked

spec = importlib.util.spec_from_file_location("run_surprise", root / "scripts" / "run_surprise.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

FIRST_LOCKED = pd.Period("2022Q1", freq="Q")


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quarters", required=True)
    ap.add_argument("--universe", default="core", choices=locked.UNIVERSES)
    ap.add_argument("--models", default="zero,mean_exp,ar_ols,ridge")
    ap.add_argument("--seeds", default="0")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        qs = [pd.Period(q, freq="Q") for q in a.quarters.split(",")]
    except ValueError as e:
        sys.exit(f"bad quarter label: {e}")
    if any(q >= FIRST_LOCKED for q in qs):
        sys.exit("dry runs take development quarters only, before 2022Q1")
    models = a.models.split(",")
    unknown = [m for m in models if m not in locked.model_names(True)]
    if unknown:
        sys.exit("unknown models: " + ", ".join(unknown))
    if "ridge_text" in models and a.universe != "sp500":
        sys.exit("ridge_text needs the sp500 universe")
    seeds = [int(s) for s in a.seeds.split(",")]
    t0 = time.time()
    blocks, meta, text = locked.load_universe(root, a.universe, "ridge_text" in models)
    dev = np.flatnonzero((meta["period_end"] < FIRST_LOCKED.start_time).to_numpy())
    jobs = locked.quarter_jobs(meta, [str(q) for q in qs], dev)
    frame, _ = locked.score_universe(a.universe, blocks, meta, jobs, models, text, seeds)
    secs = frame.attrs.pop("secs")
    tabs = locked.tables(frame, meta)
    trial = f"dry_locked_{a.universe}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out = root / "runs" / "surprise" / "locked_dry" / trial
    out.mkdir(parents=True)
    frame.to_parquet(out / "predictions.parquet", index=False)
    md = locked.render(tabs, f"dry run {a.universe} {a.quarters}")
    (out / "tables.md").write_text(md, encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"quarters": a.quarters, "models": models, "seeds": seeds, "seconds": secs, "tables": tabs}, indent=2, default=lambda o: o.item()) + "\n", encoding="utf-8")
    pooled = {m: {"n": v["n"], "mse": v["mse"], "seconds": round(secs[m], 1)} for m, v in tabs["models"].items()}
    row = {"trial": trial, "hypothesis": "dry run of the locked scoring functions on development quarters", "code_hash": rs.code_hash(), "seed": a.seeds, "pooled": pooled, "runtime_s": round(time.time() - t0, 1), "gpu_minutes": 0, "status": "diagnostic", "note": f"{a.universe} {a.quarters} {a.models}"}
    rs.append_row(rs.LEDGER, row)
    print(md)
    print("seconds per model: " + ", ".join(f"{m} {s:.1f}" for m, s in secs.items()))


if __name__ == "__main__":
    main()
