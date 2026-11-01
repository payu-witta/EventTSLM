import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description="cosine diagnostics for a cohort's pooled text vectors")
ap.add_argument("run", help="run folder holding cohort/, e.g. runs/toy")
ap.add_argument("--donor-seed", type=int, default=1000)
args = ap.parse_args()

c = Path(args.run) / "cohort"
z = np.load(c / "arrays.npz")["z"].astype(np.float64)
ex = pd.read_parquet(c / "examples.parquet")
assert len(z) == len(ex), "arrays.npz and examples.parquet are out of step"
assert np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4), "z should be unit norm, so cosine is a dot product"


# each example against the donor build_earnings drew for it, the text the mismatch variant sees
def donor(idx):
    dn = ex[f"donor_{args.donor_seed}"].to_numpy()[idx]
    ok = dn >= 0
    cos = (z[idx[ok]] * z[dn[ok]]).sum(axis=1)
    # recomputed from z, so it must agree with the cosine build_earnings stored
    assert np.allclose(cos, ex[f"cos_{args.donor_seed}"].to_numpy()[idx[ok]], atol=1e-5)
    return cos


# every pair of examples from different tickers, how alike any two releases look
def cross(idx):
    g = z[idx] @ z[idx].T
    t = ex["ticker"].to_numpy()[idx]
    return g[np.triu(t[:, None] != t[None, :], k=1)]


# each release against the same ticker's previous one, how alike one company looks to itself
def same(idx):
    s = ex.iloc[idx].sort_values(["ticker", "origin"])
    i = s.index.to_numpy()
    keep = s["ticker"].to_numpy()[1:] == s["ticker"].to_numpy()[:-1]
    return (z[i[1:]] * z[i[:-1]]).sum(axis=1)[keep]


rows = []
for split in ["train", "val", "test"]:
    idx = np.flatnonzero(ex["split"].to_numpy() == split)
    if not len(idx):
        continue
    d, x, s = donor(idx), cross(idx), same(idx)
    rows.append({"split": split, "examples": len(idx), "donor": d.mean(), "cross": x.mean(), "same": s.mean(), "gap": s.mean() - x.mean(), "n_donor": len(d), "n_cross": len(x), "n_same": len(s)})

print(f"{c}, dim {z.shape[1]}")
print(pd.DataFrame(rows).round(4).to_string(index=False))
