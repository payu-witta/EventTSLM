import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, time as dtime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

root = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")
PRIOR_CIKS = {"AVGO": [1649338, 1441634], "BLK": [1364742], "DIS": [1001039], "LIN": [884905], "APA": [6769], "FERG": [1832433], "SKYD": [813828], "STE": [1624899, 815065], "VTRS": [1623613, 69499]}

ap = argparse.ArgumentParser()
ap.add_argument("--universe", default=str(root / "configs" / "holdout_universe.txt"))
ap.add_argument("--out", default=str(root / "data" / "events"))
ap.add_argument("--start", default="2014-01-01")
ap.add_argument("--rate", type=float, default=5.0)
ap.add_argument("--name", default="holdout")
args = ap.parse_args()

out = Path(args.out)
tickers = sorted(set(Path(args.universe).read_text().split()))
pq = out / f"{args.name}_events.parquet"
mf = out / f"{args.name}_manifest.json"

ua = os.environ.get("SEC_USER_AGENT")
if not ua and (root / "secrets" / "sec_user_agent.txt").exists():
    ua = (root / "secrets" / "sec_user_agent.txt").read_text().strip()
if not ua:
    raise SystemExit("set SEC_USER_AGENT or put one line in secrets/sec_user_agent.txt")

ses = requests.Session()
ses.headers["User-Agent"] = ua
last = [0.0]


def get(url):
    for i in range(6):
        time.sleep(max(0, last[0] + 1 / args.rate - time.monotonic()))
        last[0] = time.monotonic()
        try:
            r = ses.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(5 * 2 ** i)
            continue
        if r.status_code == 404:
            return None
        if r.status_code in (403, 429, 500, 502, 503, 504):
            time.sleep(5 * 2 ** i)
            continue
        r.raise_for_status()
        return r.content
    raise SystemExit(f"giving up on {url}")


def listing(cik):
    j = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    parts = [pd.DataFrame(j["filings"]["recent"])]
    for f in j["filings"]["files"]:
        if f["filingTo"] >= args.start:
            parts.append(pd.DataFrame(json.loads(get(f"https://data.sec.gov/submissions/{f['name']}"))))
    return pd.concat(parts).assign(cik=cik)


def wall(s, kind):
    j = datetime.fromisoformat(s.rstrip("Z"))
    if kind == "utc":
        return j.replace(tzinfo=timezone.utc).astimezone(NY).replace(tzinfo=None)
    e = j - timedelta(hours=10)
    if e.replace(tzinfo=NY).utcoffset() == timedelta(hours=-4):
        e = j - timedelta(hours=8)
    return e


def fits(e, filing_date):
    if not 6 <= e.hour < 22:
        return False
    d = e.date().isoformat()
    return d == filing_date if e.time() < dtime(17, 30) else d < filing_date


now = datetime.now(timezone.utc)
tk = json.loads(get("https://www.sec.gov/files/company_tickers.json"))
cik_of = {v["ticker"]: v["cik_str"] for v in tk.values()}
miss = [t for t in tickers if t not in cik_of]
if miss:
    raise SystemExit(f"not in company_tickers.json: {miss}")

parts = []
for t in tickers:
    for c in [cik_of[t]] + PRIOR_CIKS.get(t, []):
        parts.append(listing(c).assign(ticker=t))
    print(f"{t} {cik_of[t]}", flush=True)
fl = pd.concat(parts)
fl = fl[fl["form"].isin(["8-K", "8-K/A"]) & (fl["filingDate"] >= args.start)]
fl = fl.drop_duplicates(["ticker", "accessionNumber"]).reset_index(drop=True)
if (fl["acceptanceDateTime"] == "").any():
    raise SystemExit("rows without acceptanceDateTime")

kinds = {}
for (t, c), g in fl.groupby(["ticker", "cik"]):
    sc = {k: sum(fits(wall(s, k), d) for s, d in zip(g["acceptanceDateTime"], g["filingDate"])) / len(g) for k in ["utc", "utc_plus_offset"]}
    kinds[(t, c)] = (max(sc, key=sc.get), sc)
fl["kind"] = [kinds[(t, c)][0] for t, c in zip(fl["ticker"], fl["cik"])]
et = [wall(s, k) for s, k in zip(fl["acceptanceDateTime"], fl["kind"])]

df = pd.DataFrame({
    "ticker": fl["ticker"],
    "cik": fl["cik"],
    "accession": fl["accessionNumber"],
    "form": fl["form"],
    "filing_date": fl["filingDate"],
    "items": fl["items"],
    "accepted_at": [pd.Timestamp(e.replace(tzinfo=NY)).tz_convert("UTC") for e in et],
    "accepted_et": [e.strftime("%Y-%m-%d %H:%M:%S") for e in et]
})
df["accepted_at"] = pd.to_datetime(df["accepted_at"], utc=True).astype("datetime64[ns, UTC]")
df = df.sort_values(["ticker", "accepted_at", "accession"]).reset_index(drop=True)

out.mkdir(parents=True, exist_ok=True)
df.to_parquet(pq, index=False)
er = df["items"].str.split(",").map(lambda x: "2.02" in x)
man = {
    "source": "SEC EDGAR Form 8-K and 8-K/A rows from the data.sec.gov submissions API, metadata only, no document text",
    "urls": [
        "https://www.sec.gov/files/company_tickers.json",
        "https://data.sec.gov/submissions/CIK##########.json",
        "https://data.sec.gov/submissions/CIK##########-submissions-NNN.json"
    ],
    "retrieved_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "versions": {k: version(k) for k in ["pandas", "pyarrow", "requests"]} | {"python": platform.python_version()},
    "params": {"start": args.start, "rate": args.rate},
    "time_rule": "acceptanceDateTime has a Z that is real UTC for some filers and UTC plus the New York offset for others. The reading per (ticker, cik) is the one for which more rows fall between 06:00 and 22:00 ET and agree with filingDate (same day before 17:30 ET, earlier day after). accepted_at is the resulting New York wall clock converted to UTC.",
    "time_kinds": {f"{t}/{c}": {"kind": k, "share_fitting": sc} for (t, c), (k, sc) in kinds.items()},
    "universe_sha256": hashlib.sha256(Path(args.universe).read_bytes()).hexdigest(),
    "n_tickers": len(tickers),
    "tickers": tickers,
    "ciks": {t: [cik_of[t]] + PRIOR_CIKS.get(t, []) for t in tickers},
    "n_rows": len(df),
    "n_item_202_rows": int(er.sum()),
    "n_8k_a_rows": int((df["form"] == "8-K/A").sum()),
    "counts_per_ticker": df.groupby("ticker").size().to_dict(),
    "item_202_per_ticker": df[er].groupby("ticker").size().to_dict(),
    "sha256": {pq.name: hashlib.sha256(pq.read_bytes()).hexdigest()}
}
mf.write_text(json.dumps(man, indent=2) + "\n")
print(f"wrote {len(df)} rows ({man['n_item_202_rows']} with item 2.02) to {pq}")
