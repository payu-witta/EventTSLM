import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from surprise import harness as h
from surprise.candidate import DEFAULTS, MODELS
from surprise.text import block_key, file_sha, read_block

QUARTERS = [str(p) for p in pd.period_range("2022Q1", "2026Q2", freq="Q")]
UNIVERSES = ["sp500", "core"]
BASE = ["zero", "last", "mean_exp", "consensus_only", "mean8", "ar_ols", "ridge", "lgbm"]
NEURAL = ["mlp", "tsmixer"]
TEXT = ["ridge_text"]
SEEDS = [0, 1, 2]
EXPECTED = {"sp500": {"rows": 7552, "firms": 441, "quarters": 18}, "core": {"rows": 874, "firms": 50, "quarters": 18}}
HASHES = "runs/surprise/locked_frozen/hashes.json"
FIXED = [
    "scripts/run_surprise.py", "scripts/score_locked.py", "scripts/freeze_locked.py", "scripts/dry_locked.py",
    "runs/surprise/core/paper/examples.npz", "runs/surprise/core/paper/examples.parquet", "runs/surprise/core/paper/exclusions.json",
    "runs/surprise/sp500/paper/examples.npz", "runs/surprise/sp500/paper/examples.parquet", "runs/surprise/sp500/paper/exclusions.json",
    "runs/surprise/sp500/paper/text_bge_c16k_actual.npz", "data/text/sp500/texts.parquet", "data/text/sp500/emb_bge_c16k.npz",
    "DONOTCOMMIT/protocol_v3.md", "DONOTCOMMIT/freeze_contract.md"
]
PAIRS = [("ridge", "mean_exp"), ("tsmixer", "ridge"), ("ar_ols", "mean_exp"), ("ridge", "ar_ols"), ("tsmixer", "ar_ols"), ("mlp", "ridge"), ("lgbm", "ridge"), ("ridge_text", "ridge")]
THRESH = 3.0
READINGS = {
    "adds": "tier 1: the neural model adds value",
    "direction": "tier 3: direction confirmed below the practical threshold",
    "null": "tier 4: equivalent, a confirmed null for the neural model on fresh time (confirmation evidence)",
    "loses": "the neural model loses"
}


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def frozen_paths(root):
    return sorted(p.relative_to(root).as_posix() for p in (Path(root) / "surprise").glob("*.py")) + FIXED


def hash_files(root, paths):
    return {p: file_sha(Path(root) / p) for p in paths}


def model_names(text):
    return BASE + NEURAL + (TEXT if text else [])


def model_set(text=True):
    return {m: SEEDS if m in NEURAL else [0] for m in model_names(text)}


def load_universe(root, universe, with_text=False):
    d = Path(root) / "runs" / "surprise" / universe / "paper"
    blocks, meta = h.load_examples(d)
    text = None
    if with_text:
        x, mask, tmeta, key = read_block(d / "text_bge_c16k_actual.npz")
        if key != block_key(meta, universe, "bge_c16k", "actual", base=Path(root) / "data" / "text"):
            raise ValueError("the cached text block does not match the examples and embeddings")
        text = {"x": x, "mask": mask, "meta_block": tmeta.attrs["meta_block"]}
    return blocks, meta, text


def counts(meta, idx):
    pe = meta["period_end"].iloc[idx]
    return {"rows": len(idx), "firms": int(meta["ticker"].iloc[idx].nunique()), "quarters": int(pe.dt.to_period("Q").nunique())}


def quarter_jobs(meta, quarters, allowed=None):
    pe = meta["period_end"]
    q = pe.dt.to_period("Q")
    ok = np.ones(len(meta), bool) if allowed is None else np.isin(np.arange(len(meta)), allowed)
    jobs = []
    for label in quarters:
        p = pd.Period(label, freq="Q")
        va = np.flatnonzero(((q == p).to_numpy()) & ok)
        tr = h.purge(np.flatnonzero((pe < p.start_time).to_numpy()), va, meta)
        if not len(va) or not len(tr):
            raise ValueError(f"quarter {label} has {len(va)} target rows and {len(tr)} training rows")
        jobs.append((tr, va, label))
    return jobs


def predict_job(name, seed, blocks, meta, tr, va, text):
    ar, fin, y = blocks["ar"], blocks["fin"], blocks["y_sue"]
    if name in h.BASELINES:
        f = h.BASELINES[name](ar[tr], fin[tr], meta.iloc[tr], y[tr], seed)
        return h.clip_pred(f(ar[va], fin[va], meta.iloc[va]))
    cfg = {**DEFAULTS[name], "device": "cpu"}
    if name != "ridge_text":
        f = MODELS[name](ar[tr], fin[tr], meta.iloc[tr], y[tr], cfg, seed)
        return h.clip_pred(f(ar[va], fin[va], meta.iloc[va]))
    cfg["text_dim"] = 16
    f = MODELS[name](ar[tr], fin[tr], meta.iloc[tr], y[tr], cfg, seed, {k: v[tr] for k, v in text.items()})
    return h.clip_pred(f(ar[va], fin[va], meta.iloc[va], text={k: v[va] for k, v in text.items()}))


def average(frame):
    g = frame.groupby(["model", "id"], sort=True)
    return g.agg(y=("y", "first"), pred=("pred", "mean"), label=("label", "first")).reset_index()


def score_universe(universe, blocks, meta, jobs, models, text, seeds=SEEDS):
    if "ridge_text" in models and text is None:
        raise ValueError("ridge_text needs the text block")
    y = blocks["y_sue"]
    parts = []
    secs = dict.fromkeys(models, 0.0)
    for tr, va, label in jobs:
        t0 = time.time()
        for name in models:
            t1 = time.time()
            for seed in seeds if name in NEURAL else [0]:
                p = predict_job(name, seed, blocks, meta, tr, va, text)
                parts.append(pd.DataFrame({"id": va, "model": name, "seed": seed, "y": y[va], "pred": p, "label": label}))
            secs[name] += time.time() - t1
        print(f"{universe} {label} train {len(tr)} target {len(va)} {time.time() - t0:.1f}s", flush=True)
    frame = pd.concat(parts, ignore_index=True).sort_values(["model", "seed", "id"], kind="stable").reset_index(drop=True)
    frame.attrs["secs"] = secs
    return frame, average(frame)


def excludes(iv):
    return iv["lo"] > 0 or iv["hi"] < 0


def p1_reading(rel):
    return "pass" if rel["pct"] <= -THRESH and excludes(rel["block"]) and excludes(rel["cluster"]) else "no pass"


def p2_reading(rel):
    if not (excludes(rel["block"]) and excludes(rel["cluster"])):
        return READINGS["null"]
    if rel["pct"] <= -THRESH:
        return READINGS["adds"]
    if rel["pct"] >= THRESH:
        return READINGS["loses"]
    return READINGS["direction"]


def tables(frame, meta):
    avg = average(frame)
    pred = avg.pivot(index="id", columns="model", values="pred")
    if pred.isna().any().any():
        raise ValueError("models were scored on different rows")
    ids = pred.index.to_numpy()
    y = avg.groupby("id")["y"].first().reindex(pred.index).to_numpy()
    yrs, qb, tk = (meta[c].to_numpy()[ids] for c in ("year", "qblock", "ticker"))
    names = [m for m in BASE + NEURAL + TEXT if m in pred]
    se = {m: (y - pred[m].to_numpy()) ** 2 for m in names}
    mse = {m: h.metrics(y, pred[m].to_numpy()) for m in names}
    models = {}
    for m in names:
        g = frame[frame["model"] == m]
        models[m] = {
            "n": len(ids), "firms": int(pd.Series(tk).nunique()), "quarters": int(pd.Series(qb).nunique()),
            "mse": mse[m]["mse"], "mae": mse[m]["mae"],
            "r2_mean_exp": h.r2(mse[m]["mse"], mse["mean_exp"]["mse"]) if "mean_exp" in mse else None,
            "by_year": {str(k): {"n": v["n"], "mse": v["mean"]} for k, v in h.by_year(yrs, se[m]).items()},
            "seed_mse": {str(s): h.metrics(d["y"].to_numpy(), d["pred"].to_numpy())["mse"] for s, d in g.groupby("seed")}
        }
    comps = {}
    for c, r in PAIRS:
        if c in mse and r in mse:
            d = se[c] - se[r]
            comps[f"{c}_vs_{r}"] = {"cand": c, "ref": r, "relative": h.relative(mse[c]["mse"], mse[r]["mse"], d, qb, tk), "dm_hac": h.dm_hac(d, qb)}
    p1, p2 = comps.get("ridge_vs_mean_exp"), comps.get("tsmixer_vs_ridge")
    readings = {"p1": p1_reading(p1["relative"]) if p1 else None, "p2": p2_reading(p2["relative"]) if p2 else None}
    return {"n": len(ids), "models": models, "comparisons": comps, "readings": readings}


def render(tabs, title, note=""):
    years = sorted({y for m in tabs["models"].values() for y in m["by_year"]})
    out = [f"## {title}", ""]
    if note:
        out += [note, ""]
    out += ["| model | rows | firms | quarters | MSE | MAE | R2 vs mean_exp | " + " | ".join(f"MSE {y}" for y in years) + " |", "|" + "---|" * (7 + len(years))]
    for k, m in tabs["models"].items():
        r2 = "n/a" if m["r2_mean_exp"] is None else f"{m['r2_mean_exp']:.4f}"
        yr = " | ".join(f"{m['by_year'][y]['mse']:.4f}" if y in m["by_year"] else "n/a" for y in years)
        out.append(f"| {k} | {m['n']} | {m['firms']} | {m['quarters']} | {m['mse']:.4f} | {m['mae']:.4f} | {r2} | {yr} |")
    seeds = [f"| {k} | {s} | {v:.4f} |" for k, m in tabs["models"].items() if len(m["seed_mse"]) > 1 for s, v in m["seed_mse"].items()]
    if seeds:
        out += ["", "Per-seed MSE", "", "| model | seed | MSE |", "|---|---|---|"] + seeds
    out += ["", "| comparison | relative MSE change (pct) | quarter-block 95 pct | firm-cluster 95 pct | DM t | DM p |", "|---|---|---|---|---|---|"]
    for c in tabs["comparisons"].values():
        r, b, cl, dm = c["relative"], c["relative"]["block"], c["relative"]["cluster"], c["dm_hac"]
        out.append(f"| {c['cand']} vs {c['ref']} | {r['pct']:.2f} | [{b['lo']:.2f}, {b['hi']:.2f}] | [{cl['lo']:.2f}, {cl['hi']:.2f}] | {dm['t']:.2f} | {dm['p']:.3f} |")
    for k, name in (("p1", "P1 (ridge vs mean_exp)"), ("p2", "P2 (tsmixer vs ridge)")):
        if tabs["readings"][k]:
            out += ["", f"{name}: {tabs['readings'][k]}"]
    return "\n".join(out) + "\n"
