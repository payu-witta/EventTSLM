import argparse
import json
import re
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

root = Path(__file__).resolve().parents[1]
API = "https://en.wikipedia.org/w/api.php"
TITLE = "List of S&P 500 companies"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(root / "DONOTCOMMIT"))
args = ap.parse_args()
out = Path(args.out)

ses = requests.Session()
ses.headers["User-Agent"] = "EventTSLM research fetch (contact: see repository)"
params = {"action": "query", "prop": "revisions", "rvslots": "main", "rvprop": "ids|timestamp|content", "format": "json", "formatversion": 2, "titles": TITLE}
r = ses.get(API, params=params, timeout=30)
r.raise_for_status()
rev = r.json()["query"]["pages"][0]["revisions"][0]
got = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
text = rev["slots"]["main"]["content"]


def cell_text(c):
    c = re.sub(r"<!--.*?-->", "", c, flags=re.S)
    c = re.sub(r"<ref[^>]*?/>|<ref.*?</ref>", "", c, flags=re.S)
    return c.strip()


def symbol_of(c):
    m = re.search(r"\{\{[^|}]*\|([^|}]+)", c) or re.search(r"\[\S+ ([^\]]+)\]", c)
    return (m.group(1) if m else c).strip().replace(".", "-")


def name_of(c):
    c = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", c)
    return re.sub(r"\s+", " ", c).strip()


def from_wikitext():
    body = text[text.index('id="constituents"'):]
    body = body[:body.index("\n|}")]
    rows = []
    for chunk in re.split(r"\n\|-[^\n]*", body)[1:]:
        cells = []
        for line in cell_text(chunk).split("\n"):
            if line.startswith("|"):
                cells += line.lstrip("|").split("||")
        cells = [cell_text(c) for c in cells]
        if len(cells) < 7 or not re.fullmatch(r"\d{1,10}", cells[6].strip()):
            continue
        rows.append({"symbol": symbol_of(cells[0]), "security": name_of(cells[1]), "cik": int(cells[6])})
    return pd.DataFrame(rows, columns=["symbol", "security", "cik"])


def from_html():
    url = "https://en.wikipedia.org/w/index.php"
    h = ses.get(url, params={"title": TITLE.replace(" ", "_"), "oldid": rev["revid"]}, timeout=60)
    h.raise_for_status()
    t = pd.read_html(StringIO(h.text), match="Symbol")[0]
    return pd.DataFrame({"symbol": t["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False), "security": t["Security"].astype(str).str.strip(), "cik": t["CIK"].astype("int64")})


method = "wikitext"
raw = from_wikitext()
if not 495 <= len(raw) <= 510 or raw["cik"].isna().any():
    method = "rendered html of the same revision"
    raw = from_html()
if not 495 <= len(raw) <= 510:
    raise SystemExit(f"raw list has {len(raw)} rows")

proj = sorted(set((root / "configs" / "universe.txt").read_text().split()))
hold = sorted(set((root / "configs" / "holdout_universe.txt").read_text().split()))
exposed = sorted(set(proj + hold))
ciks = {}
for f in ["manifest.json", "holdout_manifest.json"]:
    for t, v in json.loads((root / "data" / "events" / f).read_text())["ciks"].items():
        for c in [v] if isinstance(v, int) else v:
            ciks[int(c)] = t

found = [t for t in exposed if t in set(raw["symbol"])]
missing = [t for t in exposed if t not in found]

a = raw["symbol"].isin(exposed)
rows_a = raw[a]
rest = raw[~a]
b = rest["cik"].isin(list(ciks))
rows_b = rest[b]
rest = rest[~b]
drop_c = []
seen_cik = set()
seen_name = set()
keep = []
for i, row in rest.iterrows():
    if row["cik"] in seen_cik or row["security"] in seen_name:
        drop_c.append(i)
        continue
    seen_cik.add(row["cik"])
    seen_name.add(row["security"])
    keep.append(i)
rows_c = rest.loc[drop_c]
elig = rest.loc[keep].reset_index(drop=True)
perm = np.random.default_rng(20261102).permutation(len(elig))
permuted = elig["symbol"].to_numpy()[perm].tolist()


def lines(s, n=15):
    s = list(s)
    return "\n".join(" ".join(s[i:i + n]) for i in range(0, len(s), n))


def desc(df):
    return "\n".join(f"- {r.symbol} ({r.security}, CIK {r.cik})" for r in df.itertuples())


md = f"""# Fresh universe selection record

Rule: protocol_v1.md, section 6, "Fresh universe: selection rule".

## Source

Page: English Wikipedia "{TITLE}", wikitext through the MediaWiki API (action=query, prop=revisions, rvslots=main).
Retrieved (UTC): {got}
Revision id: {rev['revid']} (parent {rev['parentid']}), revision timestamp {rev['timestamp']}
Parse method: {method}

## Raw list ({len(raw)} rows, Wikipedia order, "." written as "-")

{lines(raw['symbol'])}

Sanity check: {len(found)} of the {len(exposed)} exposed tickers appear in the raw list.
Not found: {' '.join(missing) if missing else 'none'}

## Exclusions, in order

(a) Symbol is one of the {len(exposed)} exposed tickers ({len(rows_a)} rows)
{desc(rows_a)}

(b) CIK equals a CIK of an exposed ticker in data/events/manifest.json or data/events/holdout_manifest.json ({len(rows_b)} rows)
{desc(rows_b)}

(c) CIK or Security name shared with an earlier remaining row ({len(rows_c)} rows)
{desc(rows_c)}

## Eligible list ({len(elig)} rows, Wikipedia order)

{lines(elig['symbol'])}

## Permutation

numpy default_rng(20261102).permutation(len(eligible)) over the eligible list above, the permuted symbol list in order:

{lines(permuted)}
"""
out.mkdir(parents=True, exist_ok=True)
(out / "fresh_selection.md").write_text(md, encoding="utf-8", newline="\n")
(out / "fresh_candidates_permuted.txt").write_text("\n".join(permuted) + "\n", encoding="utf-8", newline="\n")
print(f"revision {rev['revid']} method {method} raw {len(raw)} exposed found {len(found)} a {len(rows_a)} b {len(rows_b)} c {len(rows_c)} eligible {len(elig)}")
