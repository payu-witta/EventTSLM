import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

HORIZON = 5
MARKET = ["mkt", "vix"]
DEFS = {
    "lpk1": "l5(pk(ahigh, alow))",
    "lrv1": "l5(log_returns(wide) ** 2)",
    "mkt": "l5(m ** 2), m = row mean over the 50 tickers of log_returns(wide)",
    "vix": "log(ext['vix_close']), ext = load_external(data/prices/external) reindexed to the session index, ffill limit 3"
}
POOL = {
    "chronos2": ["mean over non-padding tokens (real context patches, [REG] and the output patch token)", "last real context patch token (most recent input patch)"],
    "exaone": ["mean over non-padding tokens (real context patches, [REG] and the output patch token) of the input to the last encoder block", "last context patch token of the input to the last encoder block"]
}


def series(wide, name):
    from volrisk import candidate, harness
    if name == "lpk1":
        return candidate.l5(candidate.pk(wide["ahigh"], wide["alow"]))
    if name == "mkt":
        return candidate.l5(harness.log_returns(wide).mean(axis=1) ** 2).to_frame()
    if name == "vix":
        ext = harness.load_external(root / "data" / "prices" / "external", wide["close"].index)
        return np.log(ext["vix_close"]).to_frame()
    return candidate.l5(harness.log_returns(wide) ** 2)


def make_contexts(vals, pos, col, n, pad=False):
    out = []
    for p, c in zip(pos, col):
        x = vals[max(0, p - n + 1):p + 1, c].astype(np.float32)
        x[~np.isfinite(x)] = np.nan
        if pad:
            x = np.concatenate([np.full(n - len(x), np.nan, dtype=np.float32), x])
        out.append(x)
    return out


def col_names(levels):
    return [f"q{lv:g}_h{h}" for lv in levels for h in range(1, HORIZON + 1)]


def run_batches(vals, pos, col, n, batch, fn, pad=False):
    parts = []
    t0 = time.time()
    for i in range(0, len(pos), batch):
        parts.append(fn(make_contexts(vals, pos[i:i + batch], col[i:i + batch], n, pad)))
        if (i // batch) % 20 == 0:
            print(f"{min(i + batch, len(pos))}/{len(pos)} rows {time.time() - t0:.1f}s", flush=True)
    return parts


def flat(qs):
    return np.concatenate([q.transpose(0, 2, 1).reshape(len(q), -1) for q in qs]).astype(np.float32)


def stack16(parts, k):
    return np.concatenate([p[k] for p in parts]).astype(np.float16)


def forecast(pipe, vals, pos, col, n, batch):
    from volrisk import tsfm
    parts = run_batches(vals, pos, col, n, batch, lambda c: tsfm.quantiles(pipe, c, HORIZON, batch))
    return flat([p[0] for p in parts]), parts[0][1]


def embeddings(pipe, vals, pos, col, n, batch):
    from volrisk import tsfm
    parts = run_batches(vals, pos, col, n, batch, lambda c: tsfm.embed(pipe, c, batch))
    return stack16(parts, 0), stack16(parts, 1)


def forecast_exaone(model, vals, pos, col, n, batch, hidden):
    from volrisk import tsfm
    parts = run_batches(vals, pos, col, n, batch, lambda c: tsfm.exaone_quantiles(model, c, HORIZON, batch, hidden), pad=True)
    arr = flat([p[0] for p in parts])
    if not hidden:
        return arr, parts[0][1], None, None
    return arr, parts[0][1], stack16(parts, 2), stack16(parts, 3)


def save(df, tag, outdir, meta):
    path = outdir / f"{tag}.parquet"
    df.to_parquet(path)
    meta = {**meta, "file": path.name, "n_rows": len(df), "n_cols": df.shape[1], "dtype": str(df.dtypes.iloc[0]), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (outdir / f"{tag}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


def run(args):
    from volrisk import gpulock, harness, tsfm
    import torch
    t0 = datetime.now(timezone.utc)
    wide = harness.load_wide(root / "data" / "prices" / "raw.parquet")
    panel = harness.dev_panel(harness.build_panel(wide))
    mkt = args.series in MARKET
    if mkt:
        panel = panel[~panel.index.get_level_values("date").duplicated()].droplevel("ticker")
    if args.limit:
        panel = panel.iloc[:args.limit]
    vals = series(wide, args.series).to_numpy()
    pos = panel["pos"].to_numpy()
    col = np.zeros(len(pos), dtype=int) if mkt else wide["aclose"].columns.get_indexer(panel.index.get_level_values("ticker"))
    exa = args.backbone == "exaone"
    rand = args.random_init is not None
    emb = args.embed or rand
    name = "exaone" if exa else "chronos2rand" if rand else "chronos2"
    suffix = (f"_s{args.random_init}" if args.random_init else "") + (f"_n{args.limit}" if args.limit else "")
    outdir = root / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    job = f"tsfm cache {name} {'emb ' if emb else ''}{args.series} c{args.context} n{args.limit}"
    lock = gpulock.gpu(job, math.ceil(3 + len(pos) / 150 / 60)) if args.device == "cuda" else nullcontext()
    with lock:
        t1 = time.time()
        if exa:
            model = tsfm.load_exaone(args.device)
        elif rand:
            model = tsfm.random_chronos2(args.device, args.random_init)
        else:
            model = tsfm.load_chronos2(args.device)
        load_s = time.time() - t1
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        arr = mean = last = None
        if exa:
            arr, levels, mean, last = forecast_exaone(model, vals, pos, col, args.context, args.batch, args.embed)
        elif emb:
            mean, last = embeddings(model, vals, pos, col, args.context, args.batch)
        else:
            arr, levels = forecast(model, vals, pos, col, args.context, args.batch)
        run_s = time.time() - t1
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1) if args.device == "cuda" else None
    pkg = {"exaone_forecast": version("exaone-forecast")} if exa else {"chronos_forecasting": version("chronos-forecasting")}
    meta = {
        "repo": tsfm.EXAONE_REPO if exa else tsfm.REPO,
        "revision": tsfm.EXAONE_REVISION if exa else tsfm.REVISION,
        **pkg,
        "torch": torch.__version__,
        "device": args.device,
        "weights": f"random init, torch.manual_seed({args.random_init}), pinned config only" if rand else "pretrained",
        "context": args.context,
        "batch": args.batch,
        "series": f"{args.series} = {DEFS[args.series]}",
        "model_load_s": round(load_s, 2),
        "runtime_s": round(run_s, 2),
        "rows_per_s": round(len(pos) / run_s, 2),
        "peak_gpu_mb": peak,
        "start_utc": t0.isoformat(),
        "end_utc": datetime.now(timezone.utc).isoformat()
    }
    if arr is not None:
        names = col_names(levels)
        med = [names.index(f"q0.5_h{h}") for h in range(1, HORIZON + 1)]
        save(pd.DataFrame(arr, index=panel.index, columns=names), f"{name}_{args.series}_c{args.context}{suffix}", outdir, meta)
        for i in range(min(3, len(arr))):
            print(panel.index[i], "median", np.round(arr[i, med], 3), "last5 context", np.round(vals[pos[i] - 4:pos[i] + 1, col[i]], 3))
        print("finite", bool(np.isfinite(arr).all()), "q0.5 range", float(arr[:, med[0]].min()), float(arr[:, med[0]].max()))
    if mean is not None:
        cols = [f"e{i}" for i in range(mean.shape[1])]
        pools = POOL["exaone" if exa else "chronos2"]
        for kind, x, pool in zip(["emb", "emblast"], [mean, last], pools):
            save(pd.DataFrame(x, index=panel.index, columns=cols), f"{name}_{kind}_{args.series}_c{args.context}{suffix}", outdir, {**meta, "pooling": pool, "d_model": x.shape[1]})
            print(kind, "finite", bool(np.isfinite(x.astype(np.float32)).all()), "max abs", float(np.abs(x.astype(np.float32)).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", choices=["lpk1", "lrv1", "mkt", "vix"], default="lpk1")
    ap.add_argument("--backbone", choices=["chronos2", "exaone"], default="chronos2")
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--random-init", type=int, default=None)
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
    run(args)


if __name__ == "__main__":
    main()
