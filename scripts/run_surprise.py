import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

COLS = ["trial", "hypothesis", "code_hash", "config_hash", "data_hash", "seed", "per_fold", "pooled", "interval", "runtime_s", "gpu_minutes", "status", "note"]
LEDGER = root / "DONOTCOMMIT" / "trials.tsv"
REFS = ["zero", "mean_exp"]


def jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def dumps(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=jsonable)


def cell(v):
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return dumps(v)
    return str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "" if path.exists() and path.stat().st_size else "\t".join(COLS) + "\n"
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write(head + "\t".join(cell(row.get(c)) for c in COLS) + "\n")


def config_hash(model, cfg, universe, origin, mode):
    return hashlib.sha256(dumps({"model": model, "cfg": cfg, "universe": universe, "origin": origin, "eval": mode}).encode()).hexdigest()[:16]


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hash(repo=root):
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head[:12] + ("+dirty" if dirty else "")


def load_cfg(arg):
    if not arg:
        return {}
    if len(arg) < 260 and Path(arg).is_file():
        return json.loads(Path(arg).read_text(encoding="utf-8"))
    return json.loads(arg)


def fit_predict(fit, blocks, meta, jobs, seed):
    import pandas as pd
    from surprise.harness import clip_pred
    y = blocks["y_sue"]
    parts = []
    for tr, targets in jobs:
        pred = fit(blocks["ar"][tr], blocks["fin"][tr], meta.iloc[tr], y[tr], seed)
        for name, idx in targets:
            p = clip_pred(pred(blocks["ar"][idx], blocks["fin"][idx], meta.iloc[idx]))
            parts.append(pd.DataFrame({"id": idx, "y": y[idx], "pred": p, "split": name}))
    df = pd.concat(parts, ignore_index=True)
    df["year"] = meta["year"].to_numpy()[df["id"].to_numpy()]
    return df


def make_jobs(h, meta, mode):
    if mode == "paper":
        sp = h.paper_split(meta)
        return [(sp["train"], [("val", sp["val"]), ("test", sp["test"])])]
    return [(tr, [(f"fold{year}", va)]) for tr, va, year in h.chrono_folds(meta)]


def loss(df, kind="mse"):
    e = df["y"].to_numpy() - df["pred"].to_numpy()
    return e ** 2 if kind == "mse" else abs(e)


def summarize(h, meta, df, refs, mode):
    import numpy as np
    sel = df["split"].eq("test").to_numpy() if mode == "paper" else np.ones(len(df), bool)
    d0 = df[sel].reset_index(drop=True)
    r0 = {k: v[sel].reset_index(drop=True) for k, v in refs.items()}
    m = h.metrics(d0["y"].to_numpy(), d0["pred"].to_numpy())
    rm = {k: h.metrics(v["y"].to_numpy(), v["pred"].to_numpy())["mse"] for k, v in r0.items()}
    pooled = {"n": len(d0), "mse": m["mse"], "mae": m["mae"], "r2_zero": h.r2(m["mse"], rm["zero"]), "r2_mean_exp": h.r2(m["mse"], rm["mean_exp"])}

    years = d0["year"].to_numpy()
    by_mse, by_mae = h.by_year(years, loss(d0)), h.by_year(years, loss(d0, "mae"))
    by_ref = {k: h.by_year(years, loss(v)) for k, v in r0.items()}
    per_year = {str(k): {"n": by_mse[k]["n"], "mse": by_mse[k]["mean"], "mae": by_mae[k]["mean"], "r2_zero": h.r2(by_mse[k]["mean"], by_ref["zero"][k]["mean"]), "r2_mean_exp": h.r2(by_mse[k]["mean"], by_ref["mean_exp"][k]["mean"])} for k in by_mse}

    per_fold = []
    for name, g in df.groupby("split", sort=True):
        gm = h.metrics(g["y"].to_numpy(), g["pred"].to_numpy())
        gz = h.metrics(g["y"].to_numpy(), refs["zero"].loc[g.index, "pred"].to_numpy())["mse"]
        ge = h.metrics(g["y"].to_numpy(), refs["mean_exp"].loc[g.index, "pred"].to_numpy())["mse"]
        per_fold.append({"fold": name, "n": len(g), "mse": gm["mse"], "mae": gm["mae"], "r2_zero": h.r2(gm["mse"], gz), "r2_mean_exp": h.r2(gm["mse"], ge)})

    ids = d0["id"].to_numpy()
    qb = meta["qblock"].to_numpy()[ids]
    tk = meta["ticker"].to_numpy()[ids]
    interval = {}
    for k, v in r0.items():
        d = loss(d0) - loss(v)
        interval["vs_" + k] = None if not d.any() else {"relative": h.relative(m["mse"], rm[k], d, qb, tk), "dm_hac": h.dm_hac(d, qb)}
    return {"pooled": pooled, "by_year": per_year, "per_fold": per_fold, "interval": interval}


def run(a):
    from surprise import harness as h
    from surprise.candidate import DEFAULTS, MODELS
    out = root / "runs" / "surprise" / a.universe / a.origin
    if not (out / "examples.npz").exists():
        blocks, meta = h.build_examples(h.load_tables(a.universe), a.origin)
        h.save_examples(blocks, meta, out)
    blocks, meta = h.load_examples(out)
    user = load_cfg(a.config)
    if a.model in MODELS:
        cfg = {**DEFAULTS[a.model], **user, "device": a.device}
        fit = lambda ar, fin, m, y, seed: MODELS[a.model](ar, fin, m, y, cfg, seed)
    elif a.model in h.BASELINES:
        cfg = user
        fit = h.BASELINES[a.model]
    else:
        raise SystemExit(f"unknown model {a.model}")
    tdir = root / "runs" / "surprise" / "trials" / a.trial
    tdir.mkdir(parents=True, exist_ok=False)
    jobs = make_jobs(h, meta, a.eval)
    df = fit_predict(fit, blocks, meta, jobs, a.seed)
    refs = {k: fit_predict(h.BASELINES[k], blocks, meta, jobs, a.seed) for k in REFS}
    res = summarize(h, meta, df, refs, a.eval)
    df.to_parquet(tdir / "predictions.parquet")
    (tdir / "metrics.json").write_text(dumps({"model": a.model, "eval": a.eval, **res}), encoding="utf-8")
    info = {"trial": a.trial, "model": a.model, "cfg": cfg, "universe": a.universe, "origin": a.origin, "eval": a.eval, "seed": a.seed, "hypothesis": a.hypothesis, "note": a.note}
    (tdir / "config.json").write_text(dumps(info), encoding="utf-8")
    return {"config_hash": config_hash(a.model, cfg, a.universe, a.origin, a.eval), "data_hash": file_hash(out / "examples.npz"), "per_fold": res["per_fold"], "pooled": res["pooled"], "interval": res["interval"]}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="core")
    ap.add_argument("--origin", default="paper", choices=["paper", "post_release"])
    ap.add_argument("--eval", default="paper", choices=["paper", "chrono"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="")
    ap.add_argument("--trial", required=True)
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=600)
    return ap


def main():
    a = parser().parse_args()
    os.environ["OMP_NUM_THREADS"] = "8"
    if a.device != "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.time()
    row = {"trial": a.trial, "hypothesis": a.hypothesis, "seed": a.seed, "note": a.note, "code_hash": code_hash()}
    lock = threading.Lock()
    closed = []

    def close(status, note=""):
        with lock:
            if closed:
                return False
            closed.append(1)
            secs = time.time() - t0
            row.update(runtime_s=round(secs, 1), gpu_minutes=round(secs / 60, 2) if a.device == "cuda" else 0, status=status)
            if note:
                row["note"] = (a.note + " " + note).strip()
            append_row(LEDGER, row)
            return True

    def watchdog():
        time.sleep(a.limit)
        if close("crash", f"watchdog {a.limit} s"):
            os._exit(1)

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        row.update(run(a))
    except BaseException as e:
        traceback.print_exc()
        close("crash", f"{type(e).__name__}: {e}")
        sys.exit(1)
    close("diagnostic")


if __name__ == "__main__":
    main()
