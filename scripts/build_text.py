import argparse
import json
import os
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import sentence_transformers
import torch
import transformers
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from encoders import ENCODERS
from pipeline.earnings import is_earnings
from pipeline.eventtslm import build
from surprise.textdata import cap_suffix, copy_raw, dedupe_accessions, embed_new, partial_events, reinit, load_emb, sha256_file, text_table, universe_paths

ref = Path("D:/Quant/Fall 2026/EventTSLM/data/events/raw/filings")
LICENSES = {"BAAI/bge-small-en-v1.5": "mit", "ProsusAI/finbert": "apache-2.0 per the model card, not in the local cache and unverified"}
CONFIGS = {"bge": "xattn.yaml", "bge_random": "xattn.yaml", "finbert": "xattn_finbert.yaml"}

ap = argparse.ArgumentParser()
ap.add_argument("--universe", required=True, choices=["core", "sp500"])
ap.add_argument("--device", default="cpu")
ap.add_argument("--encoders", default="bge,finbert,bge_random")
ap.add_argument("--skip-embed", action="store_true")
ap.add_argument("--partial", action="store_true")
ap.add_argument("--max-chars", type=int)
ap.add_argument("--jobs", type=int, default=1)
args = ap.parse_args()

evf, raw, out = universe_paths(root, args.universe)
out.mkdir(parents=True, exist_ok=True)
mf = out / "manifest.json"
man = json.loads(mf.read_text()) if mf.exists() else {"encoders": {}}
now = lambda: pd.Timestamp.now("UTC").isoformat()


@cache
def session():
    ua = os.environ.get("SEC_USER_AGENT") or (root / "secrets" / "sec_user_agent.txt").read_text().strip()
    s = requests.Session()
    s.headers["User-Agent"] = ua
    return s


def fetch(url, path):
    for i in range(5):
        time.sleep(0.25)
        r = session().get(url, timeout=30)
        if r.status_code == 200:
            part = path.with_name(path.name + ".part")
            part.write_bytes(r.content)
            part.replace(path)
            return True
        if r.status_code == 404:
            return False
        time.sleep(5 * 2 ** i)
    raise SystemExit(f"giving up on {url}")


def stats(a):
    return f"median {np.median(a):.0f}, p90 {np.percentile(a, 90):.0f}, max {a.max()}"


tf, bf = out / "texts.parquet", out / "bodies.parquet"
if args.partial and args.universe == "core":
    raise SystemExit("--partial is for the sp500 universe")
swap = bool(man.get("partial")) and evf.exists() and not args.partial
stale = swap or (args.partial and not evf.exists())
if not tf.exists() or not bf.exists() or stale:
    if swap:
        for p in out.glob("emb_*.npz"):
            p.unlink()
        man["encoders"] = {}
        man.pop("bge_random_vs_bge_cosine_50", None)
    if evf.exists():
        ev = pd.read_parquet(evf)
        man.pop("partial", None)
    elif args.partial:
        ciks = json.loads((root / "data" / "surprise" / "sp500" / "manifest.json").read_text())["ciks"]
        ev, man["partial"] = partial_events(raw, ciks, args.jobs)
        man["partial"]["built_utc"] = now()
        print("partial table from raw folders", man["partial"])
    else:
        raise SystemExit(f"{evf} does not exist, pass --partial to build from the raw folders on disk")
    ev = ev[is_earnings(ev)].reset_index(drop=True)
    if args.universe != "core":
        keep = (root / "data" / "surprise" / "sp500" / "universe_text.txt").read_text().split()
        ev, man["duplicate_accession_tickers_dropped"] = dedupe_accessions(ev, keep)
    assert ev["accession"].is_unique
    log = {}
    if args.universe == "core":
        cp = out / "raw_copy.json"
        log = json.loads(cp.read_text()) if cp.exists() else {}
        for a in ev["accession"]:
            if not (raw / a).exists():
                raw.mkdir(parents=True, exist_ok=True)
                log[a] = copy_raw(ref / a, raw / a)
        cp.write_text(json.dumps(log, sort_keys=True, indent=1) + "\n")
        man["raw_copy"] = {"source": str(ref), "folders": len(log), "files": sum(map(len, log.values())), "sha256_mismatches": 0}
    else:
        man["raw_copy"] = None
    df, bodies, nf = text_table(ev, raw, fetch, 200, args.jobs)
    df.to_parquet(tf, index=False)
    pd.DataFrame({"sha": list(bodies), "text": list(bodies.values())}).to_parquet(bf, index=False)
    man["texts_built_utc"] = now()
    man["exhibits_fetched"] = man.get("exhibits_fetched", 0) + nf
    print(f"{len(df)} Item 2.02 rows, folders copied {len(log)}, exhibits fetched {nf}")

df = pd.read_parquet(tf)
print("source", df["source"].value_counts().to_dict())
print("text_reason", df["text_reason"].value_counts().to_dict())
print("selection_reason", df["selection_reason"].value_counts().to_dict())
man["rows"] = len(df)
man["counts"] = {"source": df["source"].value_counts().to_dict(), "text_reason": df["text_reason"].value_counts().to_dict(), "selection_reason": df["selection_reason"].value_counts().to_dict()}


def make_enc(name, cfg):
    enc = build(ENCODERS, cfg, device=args.device)
    if name == "bge_random":
        net = enc.m[0].auto_model
        reinit(net, net._init_weights, 0)
    return enc


if not args.skip_embed:
    bodies = dict(pd.read_parquet(bf).itertuples(index=False))
    ok = df[df["source"] != "missing"].reset_index(drop=True)
    sfx = cap_suffix(args.max_chars)
    for name in args.encoders.split(","):
        cfg = yaml.safe_load(open(root / "configs" / CONFIGS[name]))["encoder"]
        path = out / f"emb_{name}{sfx}.npz"
        had = path.exists()
        t0 = time.time()
        res = embed_new(path, ok, bodies, lambda: make_enc(name, cfg), args.max_chars, lambda i, k, c: print(f"{name} {i}/{k} documents, {c} chunks in this slice, {time.time() - t0:.0f}s", flush=True))
        if res is None:
            print(f"{name}{sfx}: nothing to embed")
            continue
        n, c = res
        z = load_emb(path)
        sec = time.time() - t0 + man["encoders"].get(name + sfx, {}).get("seconds", 0) * had
        man["encoders"][name + sfx] = {"model_id": cfg["model_id"], "revision": cfg["revision"], "license": LICENSES[cfg["model_id"]], "config": CONFIGS[name],
                                       "chunk": cfg["chunk"], "overlap": cfg["overlap"], "max_chars": args.max_chars, "random_init_seed": 0 if name == "bge_random" else None,
                                       "device": args.device, "embedded_utc": now(), "seconds": round(sec, 1), "gpu_minutes": round(sec / 60, 2) if args.device == "cuda" else 0,
                                       "dim": int(z["x"].shape[1]), "rows": len(z["accession"]), "unique_texts": len(set(ok["sha"])), "chunks": int(z["nchunks"].sum())}
        print(f"{name}{sfx}: ntok {stats(n)}, chunks per doc {stats(c)}, total chunks {int(z['nchunks'].sum())}, {sec:.0f}s")
        mf.write_text(json.dumps(man, indent=1, default=str) + "\n")
        torch.cuda.empty_cache()
    if "bge" in man["encoders"] and "bge_random" in man["encoders"]:
        a, b = load_emb(out / "emb_bge.npz"), load_emb(out / "emb_bge_random.npz")
        assert (a["accession"] == b["accession"]).all()
        cos = (a["x"][:50] * b["x"][:50]).sum(1)
        man["bge_random_vs_bge_cosine_50"] = {"mean": float(cos.mean()), "min": float(cos.min()), "max": float(cos.max())}
        print("bge_random vs bge cosine on 50 documents", man["bge_random_vs_bge_cosine_50"])

man["files"] = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in sorted(out.iterdir()) if p.suffix in (".parquet", ".npz", ".json") and p.name != "manifest.json"}
man["library_versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__, "pandas": pd.__version__, "numpy": np.__version__}
mf.write_text(json.dumps(man, indent=1, default=str) + "\n")
