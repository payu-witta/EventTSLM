"""Classical control for the zoo: a HAR regression of the same series, fit on each row's own context window.

For every row and step h = 1..5, regress x[t+h] on (1, x[t], mean of x[t-4..t], mean of x[t-21..t]) using only
pairs that lie inside the row's context (so nothing after the origin day), then forecast from the last day.
Deciles are the forecast plus that regression's residual deciles. Written in the zoo format as zoo_harclassic_*,
so the grid can ask whether a foundation model beats plain forecasting of the same series.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from volrisk import zoo


def har_rows(x):
    """HAR design for every day with 22 days of history: columns 1, x_t, 5-day mean, 22-day mean."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    t = np.arange(21, len(x))
    m5 = (c[t + 1] - c[t - 4]) / 5
    m22 = (c[t + 1] - c[t - 21]) / 22
    return t, np.column_stack([np.ones(len(t)), x[t], m5, m22])


def forecast_one(x, horizon=zoo.HORIZON, levels=zoo.LEVELS):
    x = x[np.isfinite(x)]
    out = np.full((horizon, len(levels)), np.nan, dtype=np.float32)
    if len(x) < 40:
        return out
    t, A = har_rows(x)
    last = A[-1]
    for h in range(1, horizon + 1):
        ok = t + h < len(x)
        b, *_ = np.linalg.lstsq(A[ok], x[t[ok] + h], rcond=None)
        resid = x[t[ok] + h] - A[ok] @ b
        out[h - 1] = last @ b + np.quantile(resid, levels)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default=str(root / "runs" / "volrisk" / "tsfm" / "contexts" / "lpk1_c512.npz"))
    ap.add_argument("--out", default=str(root / "runs" / "volrisk" / "tsfm"))
    args = ap.parse_args()
    z = np.load(args.contexts)
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(z["dates"]), z["tickers"]], names=["date", "ticker"])
    t0 = time.time()
    q = np.stack([forecast_one(zoo.trim(x)) for x in z["X"]])
    issues = zoo.check(q, z["X"])
    path = Path(args.out) / f"zoo_harclassic_{Path(args.contexts).stem}.parquet"
    zoo.to_frame(q, idx).to_parquet(path)
    meta = {"backbone": "harclassic", "contexts": Path(args.contexts).name, "rows": len(q), "levels": zoo.LEVELS, "runtime_s": round(time.time() - t0, 1),
            "model": "per-row HAR(1,5,22) OLS for each step h, deciles from in-window residuals", "issues": issues,
            "contexts_sha256": hashlib.sha256(Path(args.contexts).read_bytes()).hexdigest(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
