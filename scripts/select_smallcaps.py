"""Pick the small-cap universe: S&P SmallCap 600 members, shuffled with a fixed seed, first n that pass data checks.

The rule is fixed before any small-cap release or price reaction is looked at:
  1. today's S&P SmallCap 600 list from Wikipedia (survivorship bias: firms that left the index are missing)
  2. drop tickers already used in the project's other universes
  3. shuffle with numpy default_rng(seed)
  4. walk the shuffled list and keep a ticker when
     - its current SEC CIK filed an 8-K with Item 2.02 by --first-by (so the history starts near 2014)
     - Yahoo has prices from the first session of 2014 through the latest session
  5. stop at n tickers
Only data availability is checked, never returns or text.
"""
import argparse
import json
import os
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--first-by", default="2014-06-30", help="latest allowed date of the first Item 2.02 8-K")
ap.add_argument("--out", default=str(root / "configs" / "smallcap_universe.txt"))
ap.add_argument("--record", default=str(root / "data" / "smallcap" / "selection.json"))
ap.add_argument("--sec-cache", default=str(root / "data" / "smallcap" / "events" / "raw"), help="shared with fetch_events.py so nothing is downloaded twice")
args = ap.parse_args()

wiki = requests.Session()
wiki.headers["User-Agent"] = "EventTSLM research fetch"
h = wiki.get("https://en.wikipedia.org/w/index.php", params={"title": "List_of_S&P_600_companies"}, timeout=60)
h.raise_for_status()
t = pd.read_html(StringIO(h.text), match="Symbol")[0]
listed = pd.DataFrame({"symbol": t["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False), "cik": t["CIK"].astype("int64")})
if not 590 <= len(listed) <= 610:
    raise SystemExit(f"S&P 600 table has {len(listed)} rows")

used = set()
for f in ["universe.txt", "holdout_universe.txt", "fresh_universe.txt"]:
    used |= set((root / "configs" / f).read_text().split())
pool = listed[~listed["symbol"].isin(used)].drop_duplicates("cik").reset_index(drop=True)
order = pool["symbol"].to_numpy()[np.random.default_rng(args.seed).permutation(len(pool))]

ua = os.environ.get("SEC_USER_AGENT") or (root / "secrets" / "sec_user_agent.txt").read_text().strip()
sec = requests.Session()
sec.headers["User-Agent"] = ua
cache = Path(args.sec_cache)


def get(url, path):
    if path.exists():
        return path.read_bytes()
    for i in range(6):
        # the sec allows 10 requests a second, stay well under
        time.sleep(0.2)
        r = sec.get(url, timeout=30)
        if r.status_code == 404:
            return None
        if r.status_code == 200:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return r.content
        time.sleep(5 * 2 ** i)
    raise SystemExit(f"giving up on {url}")


tk = json.loads(get("https://www.sec.gov/files/company_tickers.json", cache / "company_tickers.json"))
cik_of = {v["ticker"]: v["cik_str"] for v in tk.values()}


def first_earnings(cik):
    sub = cache / "submissions"
    j = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", sub / f"CIK{cik:010d}.json"))
    parts = [pd.DataFrame(j["filings"]["recent"])]
    for f in j["filings"]["files"]:
        if f["filingTo"] >= "2014-01-01":
            parts.append(pd.DataFrame(json.loads(get(f"https://data.sec.gov/submissions/{f['name']}", sub / f["name"]))))
    fl = pd.concat(parts)
    e = fl[(fl["form"] == "8-K") & fl["items"].fillna("").str.split(",").map(lambda v: "2.02" in v) & (fl["filingDate"] >= "2014-01-01")]
    return e["filingDate"].min() if len(e) else None


def prices_ok(tickers):
    px = yf.download(list(tickers), start="2014-01-01", auto_adjust=False, group_by="ticker", threads=False, progress=False, timeout=30)
    last = px.index.max()
    ok = {}
    for s in tickers:
        c = px[s]["Close"].dropna() if s in px.columns.get_level_values(0) else pd.Series(dtype=float)
        ok[s] = bool(len(c)) and c.index.min() <= pd.Timestamp("2014-01-03") and c.index.max() == last
    return ok


picked, log = [], []
for i in range(0, len(order), 25):
    batch = list(order[i:i + 25])
    sec_pass = {}
    for s in batch:
        if s not in cik_of:
            sec_pass[s] = "not in SEC company_tickers.json"
            continue
        first = first_earnings(cik_of[s])
        sec_pass[s] = "" if first and first <= args.first_by else f"first Item 2.02 8-K {first}"
    px = prices_ok([s for s in batch if not sec_pass[s]])
    for s in batch:
        why = sec_pass[s] or ("" if px[s] else "prices do not cover 2014 to today")
        log.append({"symbol": s, "kept": not why, "reason": why})
        if not why and len(picked) < args.n:
            picked.append(s)
    print(f"checked {min(i + 25, len(order))}/{len(order)}, kept {len(picked)}", flush=True)
    if len(picked) >= args.n:
        break
if len(picked) < args.n:
    raise SystemExit(f"only {len(picked)} tickers pass")

Path(args.out).write_text("\n".join(sorted(picked)) + "\n")
rec = Path(args.record)
rec.parent.mkdir(parents=True, exist_ok=True)
rec.write_text(json.dumps({"retrieved_utc": pd.Timestamp.now(tz="UTC").isoformat(), "source": "Wikipedia List of S&P 600 companies", "rows": len(listed), "excluded_used": int(len(listed) - len(pool)),
                           "args": vars(args) | {"sec_cache": None}, "checked": log}, indent=2) + "\n")
print(f"wrote {len(picked)} tickers to {args.out}; dropped {sum(not r['kept'] for r in log)} of {len(log)} checked")
