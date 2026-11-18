import argparse
import hashlib
import json
import os
import platform
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from bs4 import BeautifulSoup

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from pipeline.filings import text_of

NY = ZoneInfo("America/New_York")
# the ticker now maps to a 2026 holding company, older filings sit under the old registrant
PRIOR_CIKS = {"XOM": [34088]}
ITEMS = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.04": "Mine Safety",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation",
    "2.04": "Triggering Events That Accelerate a Financial Obligation",
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting or Failure to Satisfy a Listing Rule",
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Certifying Accountant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements",
    "5.01": "Changes in Control of Registrant",
    "5.02": "Departure or Election of Directors or Officers; Compensatory Arrangements",
    "5.03": "Amendments to Articles or Bylaws; Change in Fiscal Year",
    "5.04": "Temporary Suspension of Trading Under Employee Benefit Plans",
    "5.05": "Amendments to Code of Ethics",
    "5.06": "Change in Shell Company Status",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "5.08": "Shareholder Director Nominations",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits"
}

ap = argparse.ArgumentParser()
ap.add_argument("universe")
ap.add_argument("--out", default=str(root / "data" / "events"))
ap.add_argument("--start", default="2014-01-01")
ap.add_argument("--rate", type=float, default=5.0)
ap.add_argument("--main-chars", type=int, default=3000)
ap.add_argument("--ex-chars", type=int, default=5000)
ap.add_argument("--amendments", action="store_true")
ap.add_argument("--force", action="store_true")
ap.add_argument("--items", nargs="+", default=None, help="only fetch 8-Ks that list one of these items, e.g. 2.02 for earnings")
args = ap.parse_args()

out = Path(args.out)
raw = out / "raw"
tickers = sorted(set(Path(args.universe).read_text().split()))
mf = out / "manifest.json"
pq = out / "events.parquet"
params = {"start": args.start, "main_chars": args.main_chars, "ex_chars": args.ex_chars, "amendments": args.amendments}
if args.items:
    params["items"] = sorted(args.items)
if not args.force and pq.exists() and mf.exists():
    old = json.loads(mf.read_text())
    if old["tickers"] == tickers and old["params"] == params:
        print(f"up to date, {old['n_events']} events (use --force to refetch)")
        raise SystemExit(0)

ua = os.environ.get("SEC_USER_AGENT")
if not ua and (root / "secrets" / "sec_user_agent.txt").exists():
    ua = (root / "secrets" / "sec_user_agent.txt").read_text().strip()
if not ua:
    raise SystemExit("set SEC_USER_AGENT or put one line in secrets/sec_user_agent.txt")

lock = threading.Lock()
clock = {"next": 0.0}
local = threading.local()


def get(url, path):
    if path.exists() and not args.force:
        return path.read_bytes()
    if not hasattr(local, "ses"):
        local.ses = requests.Session()
        local.ses.headers["User-Agent"] = ua
    for i in range(6):
        with lock:
            t = max(time.monotonic(), clock["next"])
            clock["next"] = t + 1 / args.rate
        time.sleep(max(0, t - time.monotonic()))
        try:
            r = local.ses.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(5 * 2 ** i)
            continue
        if r.status_code == 404:
            return None
        if r.status_code in (403, 429, 500, 502, 503, 504):
            time.sleep(5 * 2 ** i)
            continue
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(r.content)
        part.replace(path)
        return r.content
    raise SystemExit(f"giving up on {url}")


def listing(cik):
    sub = raw / "submissions"
    j = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", sub / f"CIK{cik:010d}.json"))
    parts = [pd.DataFrame(j["filings"]["recent"])]
    for f in j["filings"]["files"]:
        if f["filingTo"] >= args.start:
            parts.append(pd.DataFrame(json.loads(get(f"https://data.sec.gov/submissions/{f['name']}", sub / f["name"]))))
    return pd.concat(parts).assign(cik=cik)


def json_kind(s, acc_et):
    # the Z in acceptanceDateTime is not reliable: per company it is either real UTC or UTC plus the New York offset
    j = datetime.fromisoformat(s.rstrip("Z"))
    w = acc_et.replace(tzinfo=NY)
    if j == w.astimezone(timezone.utc).replace(tzinfo=None):
        return "utc"
    return "utc_plus_offset" if j == acc_et - 2 * w.utcoffset() else "other"


def one(r):
    nd = r.accessionNumber.replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{r.cik}/{nd}"
    d = raw / "filings" / r.accessionNumber
    h = get(f"{base}/{r.accessionNumber}-index.htm", d / "index.htm")
    if h is None:
        return None
    h = h.decode("utf8", "replace")
    acc_et = datetime.fromisoformat(re.search(r'Accepted</div>\s*<div class="info">([^<]+)<', h).group(1))
    ex = None
    for tr in BeautifulSoup(h, "lxml").select("table[summary='Document Format Files'] tr")[1:]:
        td = tr.find_all("td")
        if len(td) == 5 and td[2].a and re.fullmatch(r"EX-99\.0?1", td[3].get_text(strip=True)):
            ex = td[2].a["href"].split("?doc=")[-1]
            break
    b = get(f"{base}/{r.primaryDocument}", d / r.primaryDocument)
    body = text_of(b) if b else ""
    m = re.search(r"\bItem\s+\d\.\d\d\b", body, re.I)
    body = body[m.start():] if m else body
    bx = get(f"https://www.sec.gov{ex}", d / Path(ex).name) if ex else None
    exb = text_of(bx) if bx else ""
    codes = [c for c in r["items"].split(",") if c]
    head = f"Form {r.form}. Items: " + ("; ".join(f"{c} {ITEMS.get(c, 'Other')}" for c in codes) or "none listed")
    text = "\n\n".join(p for p in [head, body[:args.main_chars], "EX-99.1: " + exb[:args.ex_chars] if exb else ""] if p)
    acc_utc = acc_et.replace(tzinfo=NY).astimezone(timezone.utc)
    # accepted after 17:30 ET is dated and disseminated the next business day, from 06:00 ET
    avail = max(acc_utc, datetime.fromisoformat(r.filingDate).replace(hour=6, tzinfo=NY).astimezone(timezone.utc))
    return {
        "ticker": r.ticker,
        "available_at": avail,
        "event_id": f"{r.ticker}-{r.accessionNumber}",
        "source": "sec_edgar",
        "event_type": r.form,
        "text": text,
        "url": f"{base}/{r.primaryDocument}",
        "accession": r.accessionNumber,
        "cik": r.cik,
        "filing_date": r.filingDate,
        "report_date": r.reportDate,
        "items": r["items"],
        "accepted_at": acc_utc,
        "accepted_et": acc_et.strftime("%Y-%m-%d %H:%M:%S"),
        "accepted_json": r.acceptanceDateTime,
        "json_kind": json_kind(r.acceptanceDateTime, acc_et),
        "has_ex99": ex is not None,
        "body_chars": len(body),
        "ex_chars": len(exb)
    }


now = datetime.now(timezone.utc)
tk = json.loads(get("https://www.sec.gov/files/company_tickers.json", raw / "company_tickers.json"))
cik_of = {v["ticker"]: v["cik_str"] for v in tk.values()}
miss = [t for t in tickers if t not in cik_of]
if miss:
    raise SystemExit(f"not in company_tickers.json: {miss}")

parts = []
for t in tickers:
    for c in [cik_of[t]] + PRIOR_CIKS.get(t, []):
        parts.append(listing(c).assign(ticker=t))
fl = pd.concat(parts)
forms = ["8-K", "8-K/A"] if args.amendments else ["8-K"]
n_amend = int(((fl["form"] == "8-K/A") & (fl["filingDate"] >= args.start)).sum()) if not args.amendments else 0
fl = fl[fl["form"].isin(forms) & (fl["filingDate"] >= args.start)]
if args.items:
    fl = fl[fl["items"].fillna("").str.split(",").map(lambda v: bool(set(args.items) & {c.strip() for c in v}))]
fl = fl.drop_duplicates(["ticker", "accessionNumber"]).sort_values(["ticker", "acceptanceDateTime"]).reset_index(drop=True)
print(f"{len(fl)} filings for {len(tickers)} tickers, fetching documents at {args.rate}/s")

rows = []
with ThreadPoolExecutor(4) as pool:
    for i, row in enumerate(pool.map(one, [r for _, r in fl.iterrows()])):
        if row is not None:
            rows.append(row)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(fl)}")
df = pd.DataFrame(rows)
for c in ["available_at", "accepted_at"]:
    df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[ns, UTC]")
df = df.drop_duplicates("event_id").sort_values(["ticker", "available_at"]).reset_index(drop=True)

out.mkdir(parents=True, exist_ok=True)
df.to_parquet(pq, index=False)
first = df.groupby("ticker")["filing_date"].min()
man = {
    "source": "SEC EDGAR Form 8-K via data.sec.gov submissions API, filing index pages and documents on www.sec.gov",
    "urls": [
        "https://www.sec.gov/files/company_tickers.json",
        "https://data.sec.gov/submissions/CIK##########.json",
        "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{accession}-index.htm",
        "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{primary_document_or_EX-99.1}"
    ],
    "retrieved_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "note": "raw responses cached under raw/, files keep the retrieval time of the first fetch",
    "versions": {k: version(k) for k in ["pandas", "pyarrow", "requests", "beautifulsoup4", "lxml"]} | {"python": platform.python_version()},
    "params": params,
    "text_rule": "header line with form and item titles, then primary document visible text from the first 'Item N.NN' mention (drops the cover page) cut to main_chars, then EX-99.1 visible text cut to ex_chars. Whitespace collapsed, NFKC normalized, curly quotes and dashes mapped to ASCII, hidden inline XBRL header removed.",
    "time_rule": "accepted_at is the EDGAR Accepted time from the filing index page (Eastern wall clock, converted to UTC). available_at = max(accepted_at, filing_date 06:00 ET), so filings accepted after 17:30 ET count as public from 06:00 ET on their filing date.",
    "amendments": "8-K/A kept" if args.amendments else f"8-K/A dropped ({n_amend} in range)",
    "universe_sha256": hashlib.sha256(Path(args.universe).read_bytes()).hexdigest(),
    "tickers": tickers,
    "ciks": {t: [cik_of[t]] + PRIOR_CIKS.get(t, []) for t in tickers},
    "n_events": len(df),
    "counts_per_ticker": df.groupby("ticker").size().to_dict(),
    "first_filing_date": first.to_dict(),
    "late_start": [t for t in tickers if t not in first.index or first[t] > (pd.Timestamp(args.start) + pd.Timedelta(days=90)).strftime("%Y-%m-%d")],
    "dropped_no_index_page": len(fl) - len(df),
    "json_time_kinds": df["json_kind"].value_counts().to_dict(),
    "json_time_kind_by_ticker": df.groupby("ticker")["json_kind"].agg(lambda x: sorted(set(x))).to_dict(),
    "without_primary_text": int((df["body_chars"] == 0).sum()),
    "sha256": {"events.parquet": hashlib.sha256(pq.read_bytes()).hexdigest()}
}
mf.write_text(json.dumps(man, indent=2) + "\n")
print(f"wrote {len(df)} events to {pq}, json time kinds: {man['json_time_kinds']}, late start: {man['late_start']}")
