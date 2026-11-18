"""Find the smallest text signal the fusion can learn: run synthetic_control.py over drifts and seeds, then summarise.

A drift counts as learned when, on every seed, the text model calls the 5-day direction better than chance
(sign accuracy above the binomial 2-sigma line for the test size) and beats the no-text model on 5-day pinball.
Runs that already have a result.json are reused, so an interrupted sweep picks up where it stopped.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "pilot_continued.yaml"))
ap.add_argument("--name", default="film", help="prefix for the run folders")
ap.add_argument("--drifts", type=float, nargs="+", default=[0.005, 0.0025, 0.0015, 0.001, 0.0007, 0.0005, 0.0])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--out", default=str(root / "runs" / "sweep"))
ap.add_argument("--device", default="cuda")
ap.add_argument("--summary-only", action="store_true", help="skip running, only summarise existing results")
args = ap.parse_args()

out = Path(args.out)
rows = []
for d in args.drifts:
    for s in args.seeds:
        run = out / f"{args.name}_d{d:g}_s{s}"
        if not (run / "result.json").exists() and not args.summary_only:
            subprocess.run([sys.executable, str(root / "scripts" / "synthetic_control.py"), "--config", args.config, "--device", args.device,
                            "--drift", str(d), "--seed", str(s), "--out", str(run)], check=True)
        if not (run / "result.json").exists():
            continue
        r = json.loads((run / "result.json").read_text())
        rows.append({"drift": d, "seed": s, "n_test": r["n"]["test"], "sign_acc": r["text"]["sign_acc5"], "no_text_sign_acc": r["no_text"]["sign_acc5"],
                     "pinball_rel": r["text_vs_no_text_pinball5_rel"]})
if not rows:
    sys.exit("no results found")

df = pd.DataFrame(rows)
# a fair coin's sign accuracy stays under this line about 97.7% of the time
df["chance_line"] = 0.5 + 2 * np.sqrt(0.25 / df["n_test"])
df["learned"] = (df["sign_acc"] > df["chance_line"]) & (df["pinball_rel"] < 0)
by = df.groupby("drift").agg(seeds=("seed", "count"), sign_acc_mean=("sign_acc", "mean"), sign_acc_min=("sign_acc", "min"),
                             pinball_rel_mean=("pinball_rel", "mean"), learned_all=("learned", "all")).sort_index(ascending=False)
print(df.sort_values(["drift", "seed"], ascending=[False, True]).round(4).to_string(index=False))
print()
print(by.round(4).to_string())
learned = by.index[by["learned_all"] & (by.index > 0)]
print(f"\nchance line {df['chance_line'].iloc[0]:.3f}; smallest drift learned on every seed: {learned.min() if len(learned) else 'none'}")
