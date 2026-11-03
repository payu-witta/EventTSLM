import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline.filings import earnings_text

COLS = ["accession", "ticker", "cik", "available_ts", "filing_date", "items", "source", "kind", "text_reason", "chars", "sha", "exhibit_sha256", "selection_reason"]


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


def text_table(ev, raw, fetch, min_chars):
    rows, bodies, nfetched = [], {}, 0
    for r in ev.itertuples():
        row, text, n = text_row(r, raw, fetch, min_chars)
        rows.append(row)
        bodies[row["sha"]] = text
        nfetched += n
    df = pd.DataFrame(rows, columns=COLS)
    df["filing_date"] = pd.to_datetime(df["filing_date"]).astype("datetime64[ns]")
    df["available_ts"] = pd.DatetimeIndex(df["available_ts"]).as_unit("ns")
    return df, bodies, nfetched


def save_emb(path, accession, x, ntok, nchunks):
    np.savez(path, accession=np.asarray(accession).astype(str), x=np.asarray(x, np.float32), ntok=np.asarray(ntok), nchunks=np.asarray(nchunks))


def load_emb(path):
    z = np.load(path)
    return {k: z[k] for k in ["accession", "x", "ntok", "nchunks"]}


def reinit(model, init, seed):
    # transformers 5 init skips tensors flagged as loaded
    for t in [*model.modules(), *model.parameters(), *model.buffers()]:
        t._is_hf_initialized = False
    torch.manual_seed(seed)
    model.apply(init)
    return model
