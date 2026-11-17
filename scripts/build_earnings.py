import argparse
import hashlib
import json
import os
import re
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from encoders import ENCODERS
from encoders.transforms import pool
from pipeline.boilerplate import NB, fit_shared, labeled, strip
from pipeline.data import load_closes
from pipeline.earnings import aggregate, assign_splits, check_label_gaps, donor_candidates, draw_donors, is_earnings, metadata, price_windows, sha, utc
from pipeline.events import check_causal, load_events
from pipeline.eventtslm import build
from pipeline.filings import EXHIBIT_SELECTION_POLICY, earnings_text

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "pilot_continued.yaml"))
ap.add_argument("--out", default=str(root / "runs" / "pilot_continued"))
ap.add_argument("--device", default="cpu")
ap.add_argument("--offline", action="store_true", help="never fetch; an uncached exhibit is skipped")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
out = Path(args.out) / "cohort"
out.mkdir(parents=True, exist_ok=True)
raw = root / cfg["raw"]


@cache
def session():
    ua = os.environ.get("SEC_USER_AGENT") or (root / "secrets" / "sec_user_agent.txt").read_text().strip()
    s = requests.Session()
    s.headers["User-Agent"] = ua
    return s


def fetch(url, path):
    for i in range(5):
        # the sec allows 10 requests a second, stay well under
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


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


closes = load_closes(root / cfg["prices"])
ev = load_events(root / cfg["events"], tickers=list(closes.columns))
check_causal(ev)
f = ev[is_earnings(ev)].reset_index(drop=True)
print(f"{len(f)} non-amended 8-K filings with Item 2.02 for {f.ticker.nunique()} tickers")

rows, texts = [], {}
for r in f.itertuples():
    d = raw / r.accession
    primary_path = d / r.url.rsplit("/", 1)[1]
    primary = primary_path.read_bytes() if primary_path.exists() else b""
    fetched_paths = []

    def read_exhibit(href):
        p = d / Path(href).name
        if not p.exists() and not args.offline:
            if fetch(f"https://www.sec.gov{href}", p):
                fetched_paths.append(str(p))
        return p.read_bytes() if p.exists() else None

    resolved = earnings_text((d / "index.htm").read_bytes(), primary, r.url, read_exhibit, cfg["min_chars"])
    selection = resolved["selection"]
    selected = selection["documents"]
    kind = resolved["kind"]
    text, source = resolved["text"], resolved["source"]
    h = sha(text)
    texts[h] = text
    rows.append({"ticker": r.ticker, "accession": r.accession, "event_id": r.event_id, "accepted_at": r.accepted_at, "available_at": r.available_at, "origin": r.origin, "items": r.items, "exhibit_kind": kind, "added": kind is not None and not re.fullmatch(r"EX-99\.0?1", kind), "fetched": bool(fetched_paths), "exhibit_chars": resolved["exhibit_chars"], "source": source, "chars": len(text), "sha": h,
                 "selection_policy": selection["policy"], "selection_reason": selection["reason"],
                 "selection_references": ";".join(selection["references"]), "item_2_02_sha256": selection["section_sha256"],
                 "text_reason": resolved["text_reason"], "selected_exhibits": json.dumps(selected),
                 "source_documents": json.dumps(resolved["source_documents"]),
                 "primary_sha256": hashlib.sha256(primary).hexdigest() if primary else None})
fl = pd.DataFrame(rows)
fl["origin"] = pd.DatetimeIndex(fl["origin"]).as_unit("ns")
print(f"sources: {fl.source.value_counts().to_dict()}, exhibit kinds: {fl.exhibit_kind.value_counts(dropna=False).to_dict()}, fetched {int(fl.fetched.sum())}")

bp, bp_audit = cfg.get("boilerplate"), None
if bp:
    # cleaned text gets its own sha, so a raw embedding can never be reused for it
    live = fl.index[fl.source != "missing"]
    rel = [(fl.at[i, "ticker"], fl.at[i, "origin"], texts[fl.at[i, "sha"]]) for i in live]
    # the shared rule only learns from the train period
    train_end = pd.Timestamp(cfg["splits"]["train"][1], tz=fl["origin"].dt.tz)
    shared = fit_shared([(t, x) for t, o, x in rel if o <= train_end], bp["min_tickers"])
    # optional Naive Bayes, trained on the own-template rule's labels from the train period, cuts reworded boilerplate too
    nb, o = None, bp.get("nb")
    if o:
        nb_tickers, nb_sents, nb_labels = zip(*labeled([r for r in rel if r[1] <= train_end], bp["lookback"]))
        nb = NB(o["alpha"], o["min_companies"], o["min_sentences"]).fit(nb_tickers, nb_sents, nb_labels)
    clean, stats = strip(rel, shared, bp["lookback"], bp["min_keep"], nb, o["threshold"] if o else 1.0)
    fl["raw_sha"] = fl["sha"]
    fl.loc[live, "sha"] = [sha(c) for c in clean]
    fl.loc[live, "chars"] = [len(c) for c in clean]
    texts = {**{h: texts[h] for h in fl.loc[fl.source == "missing", "sha"]}, **dict(zip(fl.loc[live, "sha"], clean))}
    before = sum(s["chars_before"] for s in stats)
    bp_audit = {"settings": bp, "shared_sentences": len(shared), "chars_before": before, "chars_after": sum(s["chars_after"] for s in stats),
                "cut_own_share": sum(s["cut_own"] for s in stats) / before, "cut_shared_share": sum(s["cut_shared"] for s in stats) / before, "cut_nb_share": sum(s["cut_nb"] for s in stats) / before,
                "fallback_releases": sum(s["fallback"] for s in stats)}
    print(f"boilerplate: kept {bp_audit['chars_after'] / before:.1%} of text, {len(shared)} shared sentences, {bp_audit['fallback_releases']} fallbacks")
pd.DataFrame({"sha": list(texts), "text": list(texts.values())}).to_parquet(out / "texts.parquet", index=False)

ekey = digest(cfg["encoder"])
ef = out / f"emb_{ekey}.npz"
emb = {}
if ef.exists():
    z = np.load(ef)
    emb = {s: (x, n, c) for s, x, n, c in zip(z["sha"], z["x"], z["ntok"], z["nchunks"])}
todo = sorted(set(fl.loc[fl.source != "missing", "sha"]) - set(emb))
if todo:
    enc = build(ENCODERS, cfg["encoder"], device=args.device)
    t = time.time()
    # slices keep the cache resumable if a long run dies
    for i in range(0, len(todo), 200):
        part = todo[i:i + 200]
        x, n, c = enc.encode([texts[s] for s in part])
        emb |= {s: (x[j], n[j], c[j]) for j, s in enumerate(part)}
        keys = sorted(emb)
        np.savez(ef, sha=np.array(keys), x=np.stack([emb[s][0] for s in keys]), ntok=np.array([emb[s][1] for s in keys]), nchunks=np.array([emb[s][2] for s in keys]))
        print(f"embedded {i + len(part)}/{len(todo)} documents, {int(c.sum())} chunks in this slice, {time.time() - t:.0f}s", flush=True)
fl["ntok"] = fl["sha"].map(lambda s: emb[s][1] if s in emb else 0)
fl["nchunks"] = fl["sha"].map(lambda s: emb[s][2] if s in emb else 0)
fl.to_parquet(out / "filings.parquet", index=False)

ok = fl[fl.source != "missing"].reset_index(drop=True)
shas = sorted(set(ok["sha"]))
X = np.stack([emb[s][0] for s in shas])
ok["row"] = pd.Index(shas).get_indexer(ok["sha"])
ok["exhibit"] = ok["source"] == "exhibit"
ex, groups = aggregate(ok)
z = pool(X, groups)

H = max(cfg["horizons"])
ctx, tgt, full = price_windows(closes, ex["ticker"], ex["origin"], cfg["context_len"], H)
ex["split"] = assign_splits(ex["origin"], cfg["splits"])
ex["reason"] = np.where(~full, "incomplete prices", np.where(ex["split"] == "", "outside split windows", ""))
missing = len(fl[["ticker", "origin"]].drop_duplicates()) - len(ex)

co = ex[ex["reason"] == ""].sort_values(["origin", "ticker"])
p = co.index.to_numpy()
co = co.reset_index(drop=True)
check_label_gaps(closes.index, co["origin"], co["split"].to_numpy(), cfg["splits"], H)
assert (closes.index.get_indexer(pd.DatetimeIndex(co["origin"])) + H < len(closes.index)).all(), "a label runs past the price data"

# donors come from this pre-filter cohort, so dropping a recipient never changes anyone else's donor set
cands = donor_candidates(co, cfg["donor_days"])
co["candidates"] = [len(c) for c in cands]
co["has_donor"] = co["candidates"] > 0
for s in [cfg["donor_seed"]] + cfg["swap_seeds"]:
    dn = draw_donors(cands, s)
    has = dn >= 0
    j = np.where(has, dn, 0)
    co[f"donor_{s}"] = dn
    co[f"gap_{s}"] = np.where(has, (utc(co["close"]) - utc(co["latest_avail"])[j]) / np.timedelta64(1, "D"), np.nan)
    co[f"changed_{s}"] = has & (co["content"].to_numpy() != co["content"].to_numpy()[j])
    co[f"cos_{s}"] = np.where(has, (z[p] * z[p][j]).sum(axis=1), np.nan)

np.savez(out / "arrays.npz", context=ctx[p], target=tgt[p], z=z[p], u=metadata(co))
co.to_parquet(out / "examples.parquet", index=False)

final = co[co["has_donor"]]
by = lambda d: {k: int(v) for k, v in d.items()}
audit = {
    "exhibit_selection_policy": EXHIBIT_SELECTION_POLICY,
    "selection_reasons": by(fl["selection_reason"].value_counts()),
    "text_reasons": by(fl["text_reason"].value_counts()),
    "filings": len(fl),
    "filing_sources": by(fl["source"].value_counts()),
    "exhibit_kinds": by(fl["exhibit_kind"].value_counts()),
    "exhibits_beyond_original_fetch": int((fl["added"] & (fl["source"] == "exhibit")).sum()),
    "exhibits_fetched_this_run": int(fl["fetched"].sum()),
    "examples_formed": int(len(fl[["ticker", "origin"]].drop_duplicates())),
    "examples_without_usable_text": int(missing),
    "multi_filing_examples": int((ex["n"] > 1).sum()),
    "excluded": by(ex.loc[ex["reason"] != "", "reason"].value_counts()),
    "outside_split_by_year": by(ex.loc[ex["reason"] == "outside split windows", "origin"].dt.year.value_counts().sort_index()),
    "first_full_context_session": str(closes.index[cfg["context_len"] - 1].date()),
    "first_usable_origin": str(co["origin"].min().date()),
    "no_donor": by(co.loc[~co["has_donor"], "split"].value_counts()),
    "embedding_key": ekey,
    "splits": {}
}
if bp_audit:
    audit["boilerplate"] = bp_audit
for s, g in final.groupby("split", sort=False):
    fs = g["accessions"].str.split(";").explode()
    audit["splits"][s] = {"examples": len(g), "filings": int(fs.nunique()), "tickers": int(g["ticker"].nunique()), "origin_dates": int(g["origin"].nunique()), "first": str(g["origin"].min().date()), "last": str(g["origin"].max().date()), "exhibit_share": float(g["exhibit"].mean()), "median_tokens": float(g["tokens"].median()), "median_candidates": float(g["candidates"].median()), "donor_changed": float(g[f"changed_{cfg['donor_seed']}"].mean()), "median_donor_gap_days": float(g[f"gap_{cfg['donor_seed']}"].median())}
(out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
