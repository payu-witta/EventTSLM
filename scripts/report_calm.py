import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import harness

runs = root / "runs" / "volrisk"
FOOTER = "Amendment 1 rule: shortlist requires calm pooled QLIKE <= +2.0 percent and 2020 QLIKE <= +5.0 percent against the reference, both necessary and not sufficient. D04 caveat: every number is a development read on the same dates and tickers, rows overlap in time, and the intervals are date-block intervals on a small number of independent periods."
HEAD = ["trial", "calm pooled", "2020", "five-fold pooled", "calm vs ref [lo, hi]", "2020 vs ref [lo, hi]", "pooled vs ref [lo, hi]", "calm vs ref2 [lo, hi]", "2020 vs ref2", "pooled vs ref2", "spearman", "shortlist"]


def years_present():
    return sorted(int(p.stem.split("_")[1]) for p in (runs / "baselines").glob("forecasts_*.parquet"))


def load_one(name, year):
    p = runs / "trials" / name / f"forecasts_{year}.parquet"
    if p.exists():
        df = pd.read_parquet(p)
        return df["rv_fwd"], df["cand"]
    df = pd.read_parquet(runs / "baselines" / f"forecasts_{year}.parquet")
    return df["rv_fwd"], df[name]


def load(names, years, ref):
    rv, fc = {}, {n: {} for n in names}
    for y in years:
        rv[y], base = load_one(ref, y)
        for n in names:
            r, f = load_one(n, y)
            if not (r.index.equals(base.index) and np.allclose(r, rv[y])):
                raise ValueError(f"index mismatch for {n} in {y}")
            fc[n][y] = f
    return rv, fc


def pool(parts, ys):
    return pd.concat([parts[y] for y in ys])


def vs(rv, f, g, ys):
    r = pool(rv, ys)
    d = r.index.get_level_values("date").to_numpy()
    c = harness.compare(d, r.to_numpy(), pool(f, ys).to_numpy(), pool(g, ys).to_numpy())
    return {k: c[k] for k in ["rel_pct", "lo_pct", "hi_pct", "dm_t", "dm_p"]}


def shortlist(calm, reg):
    return "yes" if calm <= 2.0 and reg <= 5.0 else "no"


def stats(rv, fc, name, refs, groups):
    f = fc[name]
    out = {"folds": {y: harness.qlike(rv[y], f[y]) for y in rv}}
    for g, ys in groups.items():
        out[g] = harness.qlike(pool(rv, ys), pool(f, ys))
        for k, ref in refs.items():
            out[f"{g}_vs_{k}"] = vs(rv, f, fc[ref], ys)
    ys = list(rv)
    d = pool(rv, ys).index.get_level_values("date").to_numpy()
    out["spearman"] = harness.date_spearman(d, pool(rv, ys), pool(f, ys))
    out["shortlist"] = shortlist(out["calm_vs_ref"]["rel_pct"], out["regime_vs_ref"]["rel_pct"])
    return out


def cell(s, ci=True):
    t = f"{s['rel_pct']:+.1f}"
    return t + f" [{s['lo_pct']:+.1f}, {s['hi_pct']:+.1f}]" if ci else t


def row(name, s):
    cols = [name, f"{s['calm']:.4f}", f"{s['regime']:.4f}", f"{s['all']:.4f}", cell(s["calm_vs_ref"]), cell(s["regime_vs_ref"]), cell(s["all_vs_ref"]), cell(s["calm_vs_ref2"]), cell(s["regime_vs_ref2"], False), cell(s["all_vs_ref2"], False), f"{s['spearman']:.3f}", s["shortlist"]]
    return "| " + " | ".join(cols) + " |"


def report(trials, ref, ref2, calm, regime):
    names = list(dict.fromkeys(trials + [ref, ref2]))
    years = years_present()
    rv, fc = load(names, years, ref)
    groups = {"calm": calm, "regime": [regime], "all": years}
    res = {n: stats(rv, fc, n, {"ref": ref, "ref2": ref2}, groups) for n in names}
    lines = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    lines += [row(n, res[n]) for n in dict.fromkeys(trials + [ref, ref2])]
    return "\n".join(lines) + "\n\n" + FOOTER + "\n", res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--ref", default="rep_u009")
    ap.add_argument("--ref2", default="har_cal")
    ap.add_argument("--calm", nargs="+", type=int, default=[2017, 2018, 2019, 2021])
    ap.add_argument("--regime", type=int, default=2020)
    ap.add_argument("--out")
    a = ap.parse_args()
    md, res = report(a.trials, a.ref, a.ref2, a.calm, a.regime)
    print(md)
    if a.out:
        out = Path(a.out)
        out.write_text(md, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
