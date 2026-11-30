"""Run one foundation model over a contexts file and write a cache in the format run_vol.py reads.

  python scripts/tsfm_zoo/forecast.py --backbone chronos2 --contexts runs/volrisk/tsfm/contexts/lpk1_c512_sample512_s0.npz

Writes runs/volrisk/tsfm/zoo_{backbone}_{contexts name}.parquet (the zoo_ prefix keeps it apart from the older caches,
which use a different quantile grid) and a JSON with speed, checks, versions and hashes.
Before the run it checks that scoring rows of different lengths together gives the same forecast as scoring them alone.
Progress is saved every --save-every rows, so a long run that stops resumes where it left off.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import ADAPTERS, REVISIONS, TRAINING_DATA
from volrisk import zoo

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=list(ADAPTERS), required=True)
ap.add_argument("--contexts", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--out", default=str(root / "runs" / "volrisk" / "tsfm"))
ap.add_argument("--save-every", type=int, default=5000)
args = ap.parse_args()

def versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for k in ["torch", "numpy", "chronos-forecasting", "timestral", "exaone-forecast", "tirex-ts", "timesfm", "uni2ts", "toto-ts"]:
        try:
            out[k] = version(k)
        except PackageNotFoundError:
            pass
    return out


z = np.load(args.contexts)
X = z["X"]
idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(z["dates"]), z["tickers"]], names=["date", "ticker"]) if len(z["tickers"]) else pd.DatetimeIndex(z["dates"], name="date")
ctxs = [zoo.trim(x) for x in X]

t0 = time.time()
model = ADAPTERS[args.backbone]().load(args.device)
load_s = time.time() - t0
predict = lambda cs: model.predict(cs)
# mix history lengths, since padding to the longest row is where one series could leak into another
lens = np.array([len(c) for c in ctxs])
pick = np.unique(np.argsort(lens)[np.linspace(0, len(ctxs) - 1, 8).astype(int)])
gap, same = zoo.batch_invariant(predict, [ctxs[i] for i in pick])
print(f"batch invariance: max change {gap:.2e} ({'ok' if same else 'ROWS INTERACT'})", flush=True)

name = f"zoo_{args.backbone}_{Path(args.contexts).stem}"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
path = out / f"{name}.parquet"
ctx_sha = hashlib.sha256(Path(args.contexts).read_bytes()).hexdigest()
partial = out / f"{name}.partial.npz"
done = np.zeros((0, zoo.HORIZON, len(zoo.LEVELS)), dtype=np.float32)
if partial.exists():
    p = np.load(partial)
    if str(p["contexts_sha"]) == ctx_sha:
        done = p["q"]
        print(f"resuming after {len(done)} rows", flush=True)
t0 = time.time()
parts, since = [done], 0
for i in range(len(done), len(ctxs), args.batch):
    parts.append(predict(ctxs[i:i + args.batch]))
    since += len(parts[-1])
    if since >= args.save_every:
        np.savez(partial, q=np.concatenate(parts), contexts_sha=ctx_sha)
        since = 0
        print(f"{min(i + args.batch, len(ctxs))}/{len(ctxs)} rows {time.time() - t0:.1f}s, saved", flush=True)
run_s = time.time() - t0
q = np.concatenate(parts)
issues = zoo.check(q, X)
zoo.to_frame(q, idx).to_parquet(path)
med = q[:, :, zoo.LEVELS.index(0.5)].mean(axis=1)
last5 = np.array([np.nanmean(c[-5:]) for c in ctxs])
ok = np.isfinite(med) & np.isfinite(last5)
meta = {"backbone": args.backbone, "contexts": Path(args.contexts).name, "rows": len(q), "levels": zoo.LEVELS, "device": args.device, "batch": args.batch,
        "python": platform.python_version(), "model_load_s": round(load_s, 1), "runtime_s": round(run_s, 1), "rows_per_s": round((len(q) - len(done)) / max(run_s, 1e-9), 1), "revision": REVISIONS.get(args.backbone),
        "contexts_sha256": ctx_sha, "packages": versions(),
        "batch_invariance_max_change": gap, "batch_invariant": same, "issues": issues,
        "median_vs_last5_rank_corr": float(pd.Series(med[ok]).rank().corr(pd.Series(last5[ok]).rank())),
        "training_data": TRAINING_DATA[args.backbone], "written_utc": datetime.now(timezone.utc).isoformat(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
partial.unlink(missing_ok=True)
path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=2))
