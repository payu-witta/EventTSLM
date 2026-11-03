import hashlib
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import repeat
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pipeline.filings import documents, earnings_text

NY = ZoneInfo("America/New_York")
UNIVERSES = {"core": "data/events", "sp500": "data/events/extension"}
COLS = ["accession", "ticker", "cik", "available_ts", "filing_date", "items", "source", "kind", "text_reason", "chars", "sha", "exhibit_sha256", "selection_reason"]


def universe_paths(root, universe):
    base = Path(root) / UNIVERSES[universe]
    return base / "events.parquet", base / "raw" / "filings", Path(root) / "data" / "text" / universe


def available_at(accepted_et, filing_date):
    acc = datetime.fromisoformat(accepted_et).replace(tzinfo=NY).astimezone(timezone.utc)
    return max(acc, datetime.fromisoformat(filing_date).replace(hour=6, tzinfo=NY).astimezone(timezone.utc))


def info(h, label):
    m = re.search(rf'{label}</div>\s*<div class="info">([^<]+)<', h)
    return m.group(1).strip() if m else None


def scan_dir(d, tickers):
    ix = d / "index.htm"
    if not ix.exists():
        return [], "no_index"
    h = ix.read_bytes().decode("utf8", "replace")
    acc, fd = info(h, "Accepted"), info(h, "Filing Date")
    if acc is None or fd is None:
        return [], "no_index"
    prim = next(((k, href) for k, href in documents(h) if k in ("8-K", "8-K/A")), None)
    if prim is None or not (d / Path(prim[1]).name).exists():
        return [], "no_primary"
    m = re.search(r"CIK=(\d+)&(?:amp;)?action=getcompany", h)
    cik = int(m.group(1)) if m else int(d.name[:10])
    if cik not in tickers:
        return [], "unknown_cik"
    box = re.search(r'Items</div>\s*<div class="info">(.*?)</div>', h, re.S)
    items = ",".join(re.findall(r"Item\s+(\d\.\d\d)", box.group(1))) if box else ""
    rows = [{"ticker": t, "accession": d.name, "cik": cik, "available_at": available_at(acc, fd), "filing_date": fd, "items": items,
             "event_type": prim[0], "url": f"https://www.sec.gov{prim[1]}"} for t in tickers[cik]]
    return rows, None


def partial_events(raw, ciks, jobs=1):
    tickers = {}
    for t, cs in ciks.items():
        for c in cs:
            tickers.setdefault(c, []).append(t)
    skipped = {"no_index": 0, "no_primary": 0, "unknown_cik": 0}
    dirs = sorted(d for d in raw.iterdir() if d.is_dir() and not d.name.endswith(".part"))
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            res = list(ex.map(scan_dir, dirs, repeat(tickers), chunksize=100))
    else:
        res = [scan_dir(d, tickers) for d in dirs]
    rows = []
    for r, why in res:
        rows += r
        if why:
            skipped[why] += 1
    ev = pd.DataFrame(rows, columns=["ticker", "accession", "cik", "available_at", "filing_date", "items", "event_type", "url"])
    ev["available_at"] = pd.to_datetime(ev["available_at"], utc=True)
    ev = ev.sort_values(["ticker", "available_at"]).reset_index(drop=True)
    return ev, {"folders": len(dirs), "used": len(dirs) - sum(skipped.values()), **{f"skipped_{k}": v for k, v in skipped.items()}}


def dedupe_accessions(ev, keep):
    order = ev.assign(rank=~ev["ticker"].isin(keep)).sort_values("rank", kind="stable")
    first = order.drop_duplicates("accession").index
    return ev.loc[ev.index.isin(first)].reset_index(drop=True), sorted(ev.loc[~ev.index.isin(first), "ticker"].unique())


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy_raw(src, dst):
    tmp = dst.with_name(dst.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    out = {}
    for f in sorted(src.iterdir()):
        a = sha256_file(f)
        shutil.copyfile(f, tmp / f.name)
        if sha256_file(tmp / f.name) != a:
            raise ValueError(f"sha256 mismatch copying {f}")
        out[f.name] = a
    tmp.replace(dst)
    return out


def text_row(r, raw, fetch, min_chars):
    d = raw / r.accession
    p = d / r.url.rsplit("/", 1)[1]
    primary = p.read_bytes() if p.exists() else b""
    got = []

    def read_exhibit(href):
        q = d / Path(href).name
        if not q.exists() and fetch is not None and fetch(f"https://www.sec.gov{href}", q):
            got.append(q)
        return q.read_bytes() if q.exists() else None

    res = earnings_text((d / "index.htm").read_bytes(), primary, r.url, read_exhibit, min_chars)
    docs = res["source_documents"]
    row = {"accession": r.accession, "ticker": r.ticker, "cik": r.cik, "available_ts": r.available_at, "filing_date": r.filing_date, "items": r.items,
           "source": res["source"], "kind": res["kind"], "text_reason": res["text_reason"], "chars": len(res["text"]),
           "sha": hashlib.sha256(res["text"].encode()).hexdigest(), "exhibit_sha256": docs[0]["sha256"] if docs else None,
           "selection_reason": res["selection"]["reason"]}
    return row, res["text"], len(got)


def probe_rows(ev, raw, min_chars):
    asked = []

    def nofetch(url, path):
        asked.append(url)
        return False

    rows, bodies, redo = [], {}, []
    for r in ev.itertuples():
        k = len(asked)
        row, text, _ = text_row(r, raw, nofetch, min_chars)
        if len(asked) > k:
            redo.append(r.accession)
        else:
            rows.append(row)
            bodies[row["sha"]] = text
    return rows, bodies, redo


def text_table(ev, raw, fetch, min_chars, jobs=1):
    rows, bodies, redo, nfetched = [], {}, [], 0
    order = {a: i for i, a in enumerate(ev["accession"])}
    if jobs > 1:
        parts = [ev.iloc[i:i + 100] for i in range(0, len(ev), 100)]
        with ProcessPoolExecutor(jobs) as ex:
            for r, b, d in ex.map(probe_rows, parts, repeat(raw), repeat(min_chars)):
                rows += r
                bodies.update(b)
                redo += d
        ev = ev[ev["accession"].isin(redo)]
    for r in ev.itertuples():
        row, text, n = text_row(r, raw, fetch, min_chars)
        rows.append(row)
        bodies[row["sha"]] = text
        nfetched += n
    rows.sort(key=lambda r: order[r["accession"]])
    df = pd.DataFrame(rows, columns=COLS)
    df["filing_date"] = pd.to_datetime(df["filing_date"]).astype("datetime64[ns]")
    df["available_ts"] = pd.DatetimeIndex(df["available_ts"]).as_unit("ns")
    return df, bodies, nfetched


def save_emb(path, accession, x, ntok, nchunks):
    np.savez(path, accession=np.asarray(accession).astype(str), x=np.asarray(x, np.float32), ntok=np.asarray(ntok), nchunks=np.asarray(nchunks))


def load_emb(path):
    z = np.load(path)
    return {k: z[k] for k in ["accession", "x", "ntok", "nchunks"]}


def cap_suffix(max_chars):
    return f"_c{max_chars // 1000}k" if max_chars else ""


def embed_new(path, ok, bodies, get_enc, max_chars=None, log=None, step=200):
    prev = load_emb(path) if Path(path).exists() else None
    todo = ok if prev is None else ok[~ok["accession"].isin(prev["accession"])].reset_index(drop=True)
    if not len(todo):
        return None
    shas = list(dict.fromkeys(todo["sha"]))
    idx = pd.Index(shas).get_indexer(todo["sha"])
    enc = get_enc()
    xs, ns, cs = [], [], []
    for i in range(0, len(shas), step):
        x, n, c = enc.encode([bodies[s][:max_chars] for s in shas[i:i + step]])
        xs.append(x)
        ns.append(n)
        cs.append(c)
        if log:
            log(i + len(x), len(shas), int(c.sum()))
    x, n, c = np.concatenate(xs), np.concatenate(ns), np.concatenate(cs)
    new = [todo["accession"].to_numpy(), x[idx], n[idx], c[idx]]
    if prev is not None:
        new = [np.concatenate([prev[k], v]) for k, v in zip(["accession", "x", "ntok", "nchunks"], new)]
    save_emb(path, *new)
    return n, c


def reinit(model, init, seed):
    import torch

    # transformers 5 init skips tensors flagged as loaded
    for t in [*model.modules(), *model.parameters(), *model.buffers()]:
        t._is_hf_initialized = False
    torch.manual_seed(seed)
    model.apply(init)
    return model
