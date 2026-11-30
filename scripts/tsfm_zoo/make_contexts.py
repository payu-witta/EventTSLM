"""Build the input windows every foundation model reads, once, in the main environment.

Writes runs/volrisk/tsfm/contexts/{series}_c{context}[_sample{k}].npz with the (rows, context) array and the
(date, ticker) index, so each model's own environment only needs numpy, pandas and its package.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "scripts"))
from cache_tsfm import DEFS, MARKET, series
from volrisk import harness, zoo

ap = argparse.ArgumentParser()
ap.add_argument("--series", choices=list(DEFS), default="lpk1")
ap.add_argument("--context", type=int, default=512)
ap.add_argument("--sample", type=int, default=0, help="k random rows with a full context (smoke tests); 0 = every panel row")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--any-length", action="store_true", help="sample from every row, not only full-context ones")
ap.add_argument("--out", default=str(root / "runs" / "volrisk" / "tsfm" / "contexts"))
args = ap.parse_args()

wide = harness.load_wide(root / "data" / "prices" / "raw.parquet")
# development rows only: 2022 onward stays locked
panel = harness.dev_panel(harness.build_panel(wide))
if args.series in MARKET:
    panel = panel[~panel.index.get_level_values("date").duplicated()].droplevel("ticker")
vals = series(wide, args.series).to_numpy()
pos = panel["pos"].to_numpy()
col = np.zeros(len(pos), dtype=int) if args.series in MARKET else wide["aclose"].columns.get_indexer(panel.index.get_level_values("ticker"))
rows = zoo.sample_rows(pos, args.context, args.sample, args.seed, not args.any_length) if args.sample else np.arange(len(pos))
X = zoo.build_contexts(vals, pos[rows], col[rows], args.context)
idx = panel.index[rows]

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
name = f"{args.series}_c{args.context}" + (f"_sample{args.sample}_s{args.seed}" + ("_mixed" if args.any_length else "") if args.sample else "")
f = out / f"{name}.npz"
dates = idx.get_level_values("date").to_numpy().astype("datetime64[ns]")
tick = idx.get_level_values("ticker").to_numpy().astype(str) if "ticker" in idx.names else np.array([], dtype=str)
np.savez(f, X=X, dates=dates, tickers=tick)
meta = {"series": f"{args.series} = {DEFS[args.series]}", "context": args.context, "rows": len(X), "sample": args.sample, "seed": args.seed,
        "full_context_share": float(np.isfinite(X).all(axis=1).mean()), "last_origin": str(dates.max())[:10], "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
f.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=2))
