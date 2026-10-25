import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from encoders import ENCODERS
from encoders.sentence import chunk_spans
from encoders.transforms import pool
from pipeline.earnings import aggregate, chunk_sequences, utc
from pipeline.eventtslm import build

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "xattn.yaml"))
ap.add_argument("--out", default=str(root / "runs" / "xattn"))
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

t0 = time.time()
cfg = yaml.safe_load(open(args.config))
src = root / cfg["source_cohort"]
out = Path(args.out) / "cohort"
out.mkdir(parents=True, exist_ok=True)
ecfg = cfg["encoder"]
cap = cfg["fusion"]["max_chunks"]


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def filesha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cos(a, b):
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def compare(a, b):
    return {"n": len(a), "max_abs_diff": float(np.abs(a - b).max()), "min_cosine": float(cos(a, b).min())}


# examples and arrays carry the splits, donors, prices and metadata, so they are copied untouched
files = {}
for name in ["examples.parquet", "arrays.npz"]:
    shutil.copyfile(src / name, out / name)
    a, b = filesha(src / name), filesha(out / name)
    assert a == b, f"copy of {name} differs from the source"
    files[name] = {"source": a, "copy": b}
for name in ["filings.parquet", "texts.parquet"]:
    files[name] = {"source": filesha(src / name)}

# the source cache key comes from the config layout before the refactor, so take it from the source audit
old = src / f"emb_{json.loads((src / 'audit.json').read_text())['embedding_key']}.npz"
files[old.name] = {"source": filesha(old)}

ex = pd.read_parquet(out / "examples.parquet")
fl = pd.read_parquet(src / "filings.parquet")
tx = pd.read_parquet(src / "texts.parquet")
texts = dict(zip(tx["sha"], tx["text"]))
z0 = np.load(out / "arrays.npz")["z"]
o = np.load(old)
prev = {s: (x, k, n) for s, x, k, n in zip(o["sha"], o["x"], o["ntok"], o["nchunks"])}

ok = fl[fl.source != "missing"].reset_index(drop=True)
docs = sorted(set(ok["sha"]))

key = digest(ecfg, cap)
cf = out / f"chunkemb_{key}.npz"
emb = {}
if cf.exists():
    c = np.load(cf)
    emb = {s: (x, k, n, v) for s, x, k, n, v in zip(c["sha"], c["chunks"], c["ntok"], c["nchunks"], c["x"])}
todo = sorted(set(docs) - set(emb))
te = 0.0
if todo:
    enc = build(ENCODERS, ecfg, device=args.device)
    t = time.time()
    # slices keep the cache resumable if a long run dies
    for i in range(0, len(todo), 200):
        part = todo[i:i + 200]
        x, k, n, cx, _ = enc.encode([texts[s] for s in part], chunks=True)
        pad = np.zeros((len(part), cap, enc.dim), np.float32)
        m = min(cap, cx.shape[1])
        pad[:, :m] = cx[:, :m]
        emb |= {s: (pad[j], k[j], n[j], x[j]) for j, s in enumerate(part)}
        keys = sorted(emb)
        np.savez(cf, sha=np.array(keys), chunks=np.stack([emb[s][0] for s in keys]), ntok=np.array([emb[s][1] for s in keys]), nchunks=np.array([emb[s][2] for s in keys]), x=np.stack([emb[s][3] for s in keys]))
        print(f"embedded {i + len(part)}/{len(todo)} documents, {int(n.sum())} chunks in this slice, {time.time() - t:.0f}s", flush=True)
    te = time.time() - t

ntok = np.array([emb[s][1] for s in docs])
counts = np.array([emb[s][2] for s in docs])
X = np.stack([emb[s][3] for s in docs])
chunks = [emb[s][0][:min(n, cap)] for s, n in zip(docs, counts)]
fs = ok.drop_duplicates("sha").set_index("sha")
assert (fs.loc[docs, "ntok"].to_numpy() == ntok).all() and (fs.loc[docs, "nchunks"].to_numpy() == counts).all(), "token or chunk counts differ from filings.parquet"
assert all(prev[s][1] == emb[s][1] and prev[s][2] == emb[s][2] for s in docs), "token or chunk counts differ from the pooled cache"

# row is a filing position here, so the groups point at filings in the order aggregate used
ok["row"] = np.arange(len(ok))
ok["exhibit"] = ok["source"] == "exhibit"
agg, groups = aggregate(ok)
p = pd.Index(agg["id"]).get_indexer(ex["id"])
assert (p >= 0).all(), "an example has no usable filings"
groups = [groups[i] for i in p]
acc = ok["accession"].to_numpy()
align = {"examples": len(ex), "accessions_match": int(sum(";".join(acc[g]) == a for g, a in zip(groups, ex["accessions"]))), "filing_counts_match": int(sum(len(g) == n for g, n in zip(groups, ex["n"])))}
assert align["accessions_match"] == align["filing_counts_match"] == len(ex), align

fi = np.concatenate(groups)
e = np.repeat(np.arange(len(ex)), [len(g) for g in groups])
leak = {"filings_used": len(fi), "available_after_close": int((utc(ok["available_at"])[fi] > utc(ex["close"])[e]).sum()), "other_ticker_or_origin": int(((ok["ticker"].to_numpy()[fi] != ex["ticker"].to_numpy()[e]) | (ok["origin"].to_numpy()[fi] != ex["origin"].to_numpy()[e])).sum())}
assert leak["available_after_close"] == leak["other_ticker_or_origin"] == 0, leak

row = pd.Index(docs).get_indexer(ok["sha"])
dg = [row[g] for g in groups]
x, mask, total = chunk_sequences(chunks, counts, dg, cap)
ids = np.array(ex["id"].tolist())
np.savez(out / "chunks.npz", id=ids, x=x, mask=mask, total=total)

c = np.load(out / "chunks.npz")
assert sorted(c.files) == ["id", "mask", "total", "x"]
assert (c["id"] == ex["id"].to_numpy()).all(), "chunk ids are not in examples order"
norms = np.linalg.norm(c["x"], axis=2)
assert (c["mask"] == (np.arange(cap) < np.minimum(c["total"], cap)[:, None])).all(), "mask is not packed to the front"
assert not c["x"][~c["mask"]].any(), "padding is not zero"
fmt = {"x": [list(c["x"].shape), str(c["x"].dtype)], "mask": [list(c["mask"].shape), str(c["mask"].dtype)], "total": [list(c["total"].shape), str(c["total"].dtype)], "id": [list(c["id"].shape), str(c["id"].dtype)], "max_unit_norm_error": float(np.abs(norms[c["mask"]] - 1).max())}


def recon(cv, n):
    # the encoder's pooling: chunks weighted by the tokens each adds
    w = np.array([w for _, _, w in chunk_spans(n, ecfg["chunk"], ecfg["overlap"])])
    v = (w[:, None] * cv).sum(axis=0)
    return (v / np.linalg.norm(v)).astype(np.float32)


full = counts <= cap
R = np.full_like(X, np.nan)
R[full] = np.stack([recon(chunks[i], ntok[i]) for i in np.flatnonzero(full)])
X0 = np.stack([prev[s][0] for s in docs])
keep = total <= cap
zg = [g for g, k in zip(dg, keep) if k]
check = {
    "documents_new_pooled_vs_old_cache": compare(X, X0),
    "documents_chunk_reconstruction_vs_new_pooled": compare(R[full], X[full]),
    "examples_old_cache_pooled_vs_z": compare(pool(X0, dg), z0),
    "examples_new_pooled_vs_z": compare(pool(X, dg), z0),
    "untruncated_examples_chunk_reconstruction_vs_z": compare(pool(R, zg), z0[keep])
}


def stats(m):
    t = total[m]
    k = np.minimum(t, cap)
    q = lambda v: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": int(v.max())}
    return {"examples": int(m.sum()), "truncated": int((t > cap).sum()), "truncated_pct": round(100 * float((t > cap).mean()), 2), "discarded_chunks": int((t - k).sum()), "before_cap": q(t), "after_cap": q(k)}


multi = ex["n"].to_numpy() > 1
trunc = {"overall": stats(np.ones(len(ex), bool)), "by_split": {s: stats(ex["split"].to_numpy() == s) for s in ex["split"].unique()}, "by_has_donor": {str(h): stats(ex["has_donor"].to_numpy() == h) for h in [True, False]}, "single_filing": stats(~multi), "multi_filing": stats(multi), "multi_filing_examples": [{"id": i, "split": s, "filings": int(n), "chunks": int(t)} for i, s, n, t in zip(ex["id"][multi], ex["split"][multi], ex["n"][multi], total[multi])]}

audit = {
    "encoder": ecfg,
    "max_chunks": cap,
    "chunk_cache_key": key,
    "documents": len(docs),
    "documents_embedded_this_run": len(todo),
    "documents_over_cap": int((~full).sum()),
    "files": files,
    "chunks_npz": fmt,
    "alignment": align,
    "leakage": leak,
    "reconstruction": check,
    "truncation": trunc,
    "embedding_seconds": round(te, 1),
    "seconds": round(time.time() - t0, 1)
}
(out / "chunk_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
