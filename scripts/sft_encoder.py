import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from encoders import ENCODERS
from pipeline.eventtslm import build
from surprise import harness as h
from surprise import sft
from surprise.text import load_text
from surprise.textdata import sha256_file

CONFIGS = {"bge": "xattn.yaml", "finbert": "xattn_finbert.yaml"}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="core")
    ap.add_argument("--base", required=True, choices=list(CONFIGS))
    ap.add_argument("--year", required=True, choices=[*sft.YEARS, "paper", "all"])
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def report(year, tr, va, label, groups):
    n = {f"{r}{k if r == 'train' else ''}": len(v) for (r, k), v in groups.items()}
    print(f"year {year}: train rows {len(tr)}, with a label document {int((label != '').sum())}, val rows {len(va)}, documents to embed {n}, total {sum(n.values())}")


def run_year(a, meta, docs, emb, bodies, enc, params, snap, year, y_all):
    tr, va, part, label, groups = sft.plan_docs(meta, docs, emb, year, a.parts)
    report(year, tr, va, label, groups)
    keep = np.flatnonzero((label != "") & np.isfinite(y_all[tr]))
    sha = docs.set_index("accession")["sha"]
    text = lambda accs: [bodies[sha[x]] for x in accs]
    tok = enc.m.tokenizer
    ids = {}

    def fit(rows):
        rows = np.intersect1d(rows, keep)
        for x in set(label[rows]) - ids.keys():
            ids[x] = tok(bodies[sha[x]], add_special_tokens=False, truncation=False)["input_ids"]
        curve = sft.fit_reg(enc, [ids[x] for x in label[rows]], y_all[tr][rows], params, snap, a.seed, a.epochs, a.lr, a.head_lr, device=a.device)
        print(f"  fit on {len(rows)} documents, loss per epoch {[round(c, 4) for c in curve]}", flush=True)
        return enc, {"rows": len(rows), "loss": curve}

    t0 = time.time()
    arrays, curves = sft.embed_year(part[tr], groups, fit, lambda e, accs: sft.embed_texts(e, text(accs)), a.parts)
    arrays["row_part"] = part
    return tr, va, arrays, curves, time.time() - t0


def main():
    a = parser().parse_args()
    out = root / "data" / "text" / a.universe
    if a.dry_run and not (out / f"emb_{a.base}.npz").exists():
        print(f"emb_{a.base}.npz not found, counting every document with a text")
        docs = pd.read_parquet(out / "texts.parquet")
        emb = {"index": {x: i for i, x in enumerate(docs.loc[docs["source"] != "missing", "accession"])}}
    else:
        docs, emb = load_text(a.universe, a.base, root / "data" / "text")
    ex = root / "runs" / "surprise" / a.universe / "paper"
    meta = pd.read_parquet(ex / "examples.parquet")
    for c in ["period_end", "origin", *h.TS_COLS]:
        meta[c] = meta[c].dt.as_unit("ns")
    years = sft.YEARS if a.year == "all" else [a.year]
    if a.dry_run:
        for y in years:
            tr, va, part, label, groups = sft.plan_docs(meta, docs, emb, y, a.parts)
            report(y, tr, va, label, groups)
        return
    cfg = yaml.safe_load(open(root / "configs" / CONFIGS[a.base]))["encoder"]
    bodies = dict(pd.read_parquet(out / "bodies.parquet").itertuples(index=False))
    y_all = np.load(ex / "examples.npz")["y_sue"]
    enc = build(ENCODERS, cfg, device=a.device)
    params = sft.freeze(enc.m)
    snap = [p.detach().cpu().clone() for p in params]
    for y in years:
        tr, va, arrays, curves, secs = run_year(a, meta, docs, emb, bodies, enc, params, snap, y, y_all)
        path = out / f"emb_sft_{a.base}_{y}.npz"
        tmp = path.with_name(path.stem + ".part.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
        man = {"base": a.base, "model_id": cfg["model_id"], "revision": cfg["revision"], "year": y, "train_rows": len(tr), "val_rows": len(va),
               "documents": len(arrays["accession"]), "parts": a.parts, "epochs": a.epochs, "lr": a.lr, "head_lr": a.head_lr, "seed": a.seed,
               "device": a.device, "seconds": round(secs, 1), "gpu_minutes": round(secs / 60, 2) if a.device == "cuda" else 0,
               "loss": curves, "sha256": sha256_file(path), "torch": torch.__version__, "finished_utc": pd.Timestamp.now("UTC").isoformat()}
        path.with_suffix(".json").write_text(json.dumps(man, indent=1) + "\n")
        print(f"{y}: {len(arrays['accession'])} documents saved to {path}, {secs / 60:.1f} min")


if __name__ == "__main__":
    main()
