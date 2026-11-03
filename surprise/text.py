import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from encoders.transforms import fit_projection, project

SLOTS = 8
MODES = ["actual", "previous", "donor", "shifted", "one"]
DAY = 86400 * 10**9
NAT = np.iinfo(np.int64).min
TEXT_DIR = Path(__file__).resolve().parents[1] / "data" / "text"


def ns(s):
    t = pd.DatetimeIndex(s)
    t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    return t.as_unit("ns").asi8


def load_text(universe, encoder, base=None):
    d = Path(base or TEXT_DIR) / universe
    docs = pd.read_parquet(d / "texts.parquet")
    z = np.load(d / f"emb_{encoder}.npz")
    acc = [str(a) for a in z["accession"]]
    docs = docs.merge(pd.DataFrame({"accession": acc, "nchunks": z["nchunks"], "ntok": z["ntok"]}), on="accession", how="left")
    return docs, {"index": {a: i for i, a in enumerate(acc)}, "x": z["x"]}


def counts_at(ts, start, cnt, o, fid):
    c = np.zeros(len(o), np.int64)
    for f in range(len(start)):
        m = fid == f
        if m.any():
            c[m] = np.searchsorted(ts[start[f]:start[f] + cnt[f]], o[m], side="right")
    return c


def window_slots(st, c):
    pos = c[:, None] - SLOTS + np.arange(SLOTS)[None, :]
    return np.where(pos >= 0, st[:, None] + pos, -1)


def donor_slots(sel, ts, start, cnt, o, fid, seed):
    n = len(o)
    out = np.full((n, SLOTS), -1)
    if not len(start):
        return out
    c = np.stack([np.searchsorted(ts[start[f]:start[f] + cnt[f]], o, side="right") for f in range(len(start))]).astype(np.int32)
    valid = c > 0
    own = np.flatnonzero(fid >= 0)
    valid[fid[own], own] = False
    nv = valid.sum(0)
    cum = np.cumsum(valid, axis=0, dtype=np.int32)
    rng = np.random.default_rng(seed)
    cols = np.arange(n)
    for s in range(SLOTS):
        r = np.floor(rng.random(n) * nv).astype(np.int64)
        f = (cum > r[None, :]).argmax(axis=0)
        doc = start[f] + c[f, cols] - 1
        out[:, s] = np.where((nv > 0) & (sel[:, s] >= 0), doc, -1)
    return out


def select_slots(meta, docs, emb, mode, seed=0, leak_ok=False):
    if mode not in MODES:
        raise ValueError(f"unknown text mode {mode}")
    if mode == "shifted" and not leak_ok:
        raise ValueError("shifted mode reads future documents, pass leak_ok=True")
    d = docs[(docs["source"] != "missing") & docs["accession"].isin(emb["index"])].copy()
    d["ts"] = ns(d["available_ts"])
    d = d.sort_values(["ticker", "ts", "accession"], kind="stable").reset_index(drop=True)
    ts = d["ts"].to_numpy()
    codes, firms = pd.factorize(d["ticker"])
    start = np.searchsorted(codes, np.arange(len(firms)))
    cnt = np.bincount(codes, minlength=len(firms))
    fid = pd.Index(firms).get_indexer(meta["ticker"])
    o = ns(meta["origin_ts"])
    c = counts_at(ts, start, cnt, o, fid)
    fi = np.where(fid >= 0, fid, len(start))
    st = np.append(start, 0)[fi]
    nf = np.append(cnt, 0)[fi]

    sel = window_slots(st, c)
    if mode == "previous":
        sel = window_slots(st, np.maximum(c - 1, 0))
    elif mode == "one":
        sel[:, :-1] = -1
    elif mode == "donor":
        sel = donor_slots(sel, ts, start, cnt, o, fid, seed)
    elif mode == "shifted":
        sel[:, -1] = np.where(c < nf, st + c, -1)

    ok = sel >= 0
    s = np.where(ok, sel, 0)
    leak = ok & (ts[s] > o[:, None])
    if mode != "shifted" and leak.any():
        raise AssertionError(f"{int(leak.sum())} slots hold documents newer than the origin")
    if mode == "donor" and ok.any():
        own = d["ticker"].to_numpy()[s] == meta["ticker"].to_numpy()[:, None]
        if (own & ok).any():
            raise AssertionError("donor slot holds the firm's own document")
    return d, sel, ok


def text_block(meta, docs, emb, mode, seed=0, leak_ok=False):
    d, sel, ok = select_slots(meta, docs, emb, mode, seed, leak_ok)
    ts = d["ts"].to_numpy()
    o = ns(meta["origin_ts"])
    s = np.where(ok, sel, 0)
    leak = ok & (ts[s] > o[:, None])
    row = np.append(d["accession"].map(emb["index"]).to_numpy(), 0)
    ts = np.append(ts, 0)
    x = emb["x"][row[s]].astype(np.float32)
    x[~ok] = 0
    hour = pd.to_datetime(ts, unit="ns", utc=True).tz_convert("America/New_York").hour.to_numpy()
    chars = np.append(d["chars"].to_numpy(float), 1)
    nch = np.append(d["nchunks"].to_numpy(float), 1)
    exh = np.append((d["source"] == "exhibit").to_numpy(float), 0)
    age = (o[:, None] - ts[s]) / DAY
    mb = np.stack([np.log(np.maximum(chars[s], 1)), np.log(np.maximum(nch[s], 1)), exh[s], hour[s] / 24, age / 365], axis=2).astype(np.float32)
    mb[~ok] = 0

    newest = np.where(ok, ts[s], NAT).max(axis=1)
    has = ok.any(axis=1)
    tmeta = pd.DataFrame({
        "n_docs": ok.sum(axis=1),
        "newest_doc_ts": pd.DatetimeIndex(pd.to_datetime(newest, unit="ns", utc=True)).as_unit("ns"),
        "newest_doc_age_days": np.where(has, (o - newest) / DAY, np.nan),
        "n_leak": leak.sum(axis=1)
    }, index=meta.index)
    tmeta.attrs["meta_block"] = mb
    return x, ok, tmeta


def train_docs(x, mask):
    return np.unique(x[mask], axis=0)


def pca_fit(docs_x, d):
    docs_x = np.asarray(docs_x, dtype=np.float64)
    return fit_projection(docs_x, min(d, *docs_x.shape))


def pca_apply(x, mask, proj):
    z = project(np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1]), proj).reshape(*x.shape[:2], -1)
    return np.where(mask[:, :, None], z, 0.0)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def block_key(meta, universe, encoder, mode, seed=0, base=None):
    d = Path(base or TEXT_DIR) / universe
    h = hashlib.sha256()
    for name in ("texts.parquet", f"emb_{encoder}.npz"):
        h.update(file_sha(d / name).encode())
    h.update(ns(meta["origin_ts"]).tobytes())
    h.update("|".join(meta["ticker"]).encode())
    h.update(f"{mode}|{seed}".encode())
    return h.hexdigest()


def save_block(path, x, mask, tmeta, key):
    np.savez(path, x=x, mask=mask, meta_block=tmeta.attrs["meta_block"], n_docs=tmeta["n_docs"].to_numpy(), newest_doc_ts=ns(tmeta["newest_doc_ts"]), newest_doc_age_days=tmeta["newest_doc_age_days"].to_numpy(), n_leak=tmeta["n_leak"].to_numpy(), key=np.array(key))


def read_block(path):
    z = np.load(path)
    tmeta = pd.DataFrame({"n_docs": z["n_docs"], "newest_doc_ts": pd.DatetimeIndex(pd.to_datetime(z["newest_doc_ts"], unit="ns", utc=True)).as_unit("ns"), "newest_doc_age_days": z["newest_doc_age_days"], "n_leak": z["n_leak"]})
    tmeta.attrs["meta_block"] = z["meta_block"]
    return z["x"], z["mask"], tmeta, str(z["key"])


def cached_block(path, meta, universe, encoder, mode, leak_ok=False, seed=0, base=None):
    if mode == "shifted" and not leak_ok:
        raise ValueError("shifted mode reads future documents, pass leak_ok=True")
    path = Path(path)
    key = block_key(meta, universe, encoder, mode, seed, base)
    if path.exists():
        x, mask, tmeta, got = read_block(path)
        if got == key:
            return x, mask, tmeta
    docs, emb = load_text(universe, encoder, base)
    x, mask, tmeta = text_block(meta, docs, emb, mode, seed, leak_ok)
    save_block(path, x, mask, tmeta, key)
    return x, mask, tmeta


def sft_path(universe, base, year, root=None):
    return Path(root or TEXT_DIR) / universe / f"emb_sft_{base}_{year}.npz"


def load_sft(universe, base, year, root=None):
    p = sft_path(universe, base, year, root)
    if not p.exists():
        raise FileNotFoundError(f"missing {p}, run scripts/sft_encoder.py --universe {universe} --base {base} --year {year}")
    z = np.load(p)
    return pd.read_parquet(p.with_name("texts.parquet")), {k: z[k] for k in ["accession", "x", "ntok", "nchunks", "part", "role", "row_part"]}


def sft_block(meta, docs, z, mode, part):
    if mode not in ("actual", "previous", "one"):
        raise ValueError(f"sft embeddings cover each row's own documents, mode {mode} is not supported")
    n = len(meta)
    x = np.zeros((n, SLOTS, z["x"].shape[1]), np.float32)
    mask = np.zeros((n, SLOTS), bool)
    mb = np.zeros((n, SLOTS, 5), np.float32)
    nd = np.zeros(n, np.int64)
    newest = np.full(n, NAT)
    age = np.full(n, np.nan)
    leak = np.zeros(n, np.int64)
    for k in np.unique(part[part > -2]):
        g = np.flatnonzero(part == k)
        hit = np.flatnonzero((z["role"] == ("val" if k == -1 else "train")) & (z["part"] == k))
        acc = [str(a) for a in z["accession"][hit]]
        emb = {"index": {a: i for i, a in enumerate(acc)}, "x": z["x"][hit]}
        dg = docs.merge(pd.DataFrame({"accession": acc, "nchunks": z["nchunks"][hit], "ntok": z["ntok"][hit]}), on="accession")
        xg, mg, tg = text_block(meta.iloc[g], dg, emb, mode)
        x[g], mask[g], mb[g] = xg, mg, tg.attrs["meta_block"]
        nd[g], newest[g], age[g], leak[g] = tg["n_docs"], ns(tg["newest_doc_ts"]), tg["newest_doc_age_days"], tg["n_leak"]
    tmeta = pd.DataFrame({"n_docs": nd, "newest_doc_ts": pd.DatetimeIndex(pd.to_datetime(newest, unit="ns", utc=True)).as_unit("ns"), "newest_doc_age_days": age, "n_leak": leak}, index=meta.index)
    tmeta.attrs["meta_block"] = mb
    return x, mask, tmeta
