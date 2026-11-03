import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

HORIZON = 5
DEFS = {"lpk1": "l5(pk(ahigh, alow))", "lrv1": "l5(log_returns(wide) ** 2)"}


def series(wide, name):
    from volrisk import candidate, harness
    if name == "lpk1":
        return candidate.l5(candidate.pk(wide["ahigh"], wide["alow"]))
    return candidate.l5(harness.log_returns(wide) ** 2)


def make_contexts(vals, pos, col, n):
    out = []
    for p, c in zip(pos, col):
        x = vals[max(0, p - n + 1):p + 1, c].astype(np.float32)
        x[~np.isfinite(x)] = np.nan
        out.append(x)
    return out


def col_names(levels):
    return [f"q{lv:g}_h{h}" for lv in levels for h in range(1, HORIZON + 1)]


def forecast(pipe, vals, pos, col, n, batch):
    from volrisk import tsfm
    parts = []
    t0 = time.time()
    for i in range(0, len(pos), batch):
        q, levels = tsfm.quantiles(pipe, make_contexts(vals, pos[i:i + batch], col[i:i + batch], n), HORIZON, batch)
        parts.append(q.transpose(0, 2, 1).reshape(len(q), -1))
        if (i // batch) % 20 == 0:
            print(f"{i + len(q)}/{len(pos)} rows {time.time() - t0:.1f}s", flush=True)
    return np.concatenate(parts).astype(np.float32), levels


def run(args):
    from volrisk import harness, tsfm
    import torch
    t0 = datetime.now(timezone.utc)
    wide = harness.load_wide(root / "data" / "prices" / "raw.parquet")
    panel = harness.dev_panel(harness.build_panel(wide))
    if args.limit:
        panel = panel.iloc[:args.limit]
    vals = series(wide, args.series).to_numpy()
    pos = panel["pos"].to_numpy()
    col = wide["aclose"].columns.get_indexer(panel.index.get_level_values("ticker"))
    t1 = time.time()
    pipe = tsfm.load_chronos2(args.device)
    load_s = time.time() - t1
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    arr, levels = forecast(pipe, vals, pos, col, args.context, args.batch)
    run_s = time.time() - t1
    out = pd.DataFrame(arr, index=panel.index, columns=col_names(levels))
    tag = f"chronos2_{args.series}_c{args.context}" + (f"_n{args.limit}" if args.limit else "")
    outdir = root / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(outdir / f"{tag}.parquet")
    meta = {
        "repo": tsfm.REPO,
        "revision": tsfm.REVISION,
        "chronos_forecasting": version("chronos-forecasting"),
        "torch": torch.__version__,
        "device": args.device,
        "context": args.context,
        "batch": args.batch,
        "series": f"{args.series} = {DEFS[args.series]}",
        "n_rows": len(out),
        "model_load_s": round(load_s, 2),
        "runtime_s": round(run_s, 2),
        "rows_per_s": round(len(out) / run_s, 2),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if args.device == "cuda" else None,
        "sha256": hashlib.sha256((outdir / f"{tag}.parquet").read_bytes()).hexdigest(),
        "start_utc": t0.isoformat(),
        "end_utc": datetime.now(timezone.utc).isoformat()
    }
    (outdir / f"{tag}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    for i in range(min(3, len(out))):
        med = [out.iloc[i][f"q0.5_h{h}"] for h in range(1, HORIZON + 1)]
        print(out.index[i], "median", np.round(med, 3), "last5 context", np.round(vals[pos[i] - 4:pos[i] + 1, col[i]], 3))
    print("finite", bool(np.isfinite(arr).all()), "q0.5 range", float(out["q0.5_h1"].min()), float(out["q0.5_h1"].max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", choices=["lpk1", "lrv1"], default="lpk1")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/volrisk/tsfm")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.device == "cuda" else ""
    os.environ["OMP_NUM_THREADS"] = "8"
    if args.device == "cpu":
        import torch
        torch.set_num_threads(8)
    if args.device == "cuda":
        from volrisk import gpulock
        n = args.limit or 87900
        with gpulock.gpu(f"tsfm cache chronos2 {args.series} c{args.context} n{args.limit}", math.ceil(3 + n / 150 / 60)):
            run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
