import argparse
import hashlib
import json
import platform
import shutil
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

root = Path(__file__).resolve().parents[1]
REF = "D:/Quant/Fall 2026/EventTSLM/data/events/raw/submissions"

ap = argparse.ArgumentParser()
ap.add_argument("universe")
ap.add_argument("--universe-name", required=True)
ap.add_argument("--out")
ap.add_argument("--fetch-submissions", action="store_true")
ap.add_argument("--refresh-submissions", dest="refresh_main", action="store_true")
ap.add_argument("--submissions-start", default="2007-01-01")
ap.add_argument("--ref-submissions", default=REF)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

out = Path(args.out or root / "data" / "surprise" / args.universe_name)
tickers = sorted(set(Path(args.universe).read_text().split()))
mf = out / "manifest.json"
man = json.loads(mf.read_text()) if mf.exists() else {}
ua = (root / "secrets" / "sec_user_agent.txt").read_text().strip()
ses = requests.Session()
ses.headers["User-Agent"] = ua
now = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for d in ("companyfacts", "submissions"):
    (out / d).mkdir(parents=True, exist_ok=True)


def get(url, path):
    for k in range(5):
        try:
            r = ses.get(url, timeout=60)
        except requests.RequestException:
            time.sleep(5 * 2 ** k)
            continue
        time.sleep(0.25)
        if r.status_code == 404:
            return False
        if r.status_code == 200:
            part = path.with_name(path.name + ".part")
            part.write_bytes(r.content)
            part.replace(path)
            return True
        time.sleep(5 * 2 ** k)
    raise SystemExit(f"giving up on {url}")


def entry(p, **kw):
    return {"sha256": sha(p), "bytes": p.stat().st_size} | kw


pq = out / "earnings_yahoo.parquet"
if args.force or not pq.exists():
    t0 = now()
    frames, errs, failed = [], [], []
    for t in tickers:
        for o in (0, 100, 200):
            df = None
            for k in range(3):
                try:
                    df = yf.Ticker(t).get_earnings_dates(limit=100, offset=o)
                    break
                except Exception as e:
                    errs.append({"ticker": t, "offset": o, "try": k, "err": f"{type(e).__name__}: {str(e)[:200]}"})
                    time.sleep(5 * 2 ** k)
            else:
                failed.append((t, o))
            time.sleep(0.5)
            if df is None or len(df) == 0:
                break
            df = df.rename_axis("earnings_date").reset_index()
            frames.append(df.rename(columns={"EPS Estimate": "eps_estimate", "Reported EPS": "eps_reported", "Surprise(%)": "surprise_pct"}).assign(ticker=t, offset=o))
        print(t, sum(len(f) for f in frames if f.ticker.iloc[0] == t), flush=True)
    if failed:
        raise SystemExit(f"yahoo pages failed after retries: {failed}")
    ed = pd.concat(frames, ignore_index=True)[["ticker", "earnings_date", "eps_estimate", "eps_reported", "surprise_pct", "offset"]]
    ed.to_parquet(pq, index=False)
    man["yahoo"] = {
        "url_pattern": "https://finance.yahoo.com/calendar/earnings?symbol={ticker}&offset={offset}&size=100",
        "call": "yf.Ticker(t).get_earnings_dates(limit=100, offset=o), fresh Ticker per call, offsets 0 100 200, 0.5 s sleep, stop at first empty page",
        "retrieved_utc_start": t0,
        "retrieved_utc_end": now(),
        "errors": errs,
        "rows_per_ticker": ed.groupby("ticker").size().to_dict()
    }
man.setdefault("yahoo", {})["earnings_yahoo.parquet"] = entry(pq, rows=len(pd.read_parquet(pq)))

tk_path = out / "company_tickers.json"
if args.force or not tk_path.exists():
    get("https://www.sec.gov/files/company_tickers.json", tk_path)
    man["company_tickers"] = {"url": "https://www.sec.gov/files/company_tickers.json", "retrieved_utc": now()}
man.setdefault("company_tickers", {"url": "https://www.sec.gov/files/company_tickers.json"})["sha256"] = sha(tk_path)
cik_of = {v["ticker"]: v["cik_str"] for v in json.loads(tk_path.read_bytes()).values()}
extra = {}
if (root / "data" / "events" / "manifest.json").exists():
    extra = json.loads((root / "data" / "events" / "manifest.json").read_text()).get("ciks", {})
ciks, no_cik = {}, []
for t in tickers:
    cs = ([cik_of[t]] if t in cik_of else []) + [c for c in extra.get(t, []) if c != cik_of.get(t)]
    if cs:
        ciks[t] = cs
    else:
        no_cik.append(t)
if no_cik and args.universe_name == "core":
    raise SystemExit(f"no cik for {no_cik}")

cf = man.setdefault("companyfacts", {"url_pattern": "https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json", "files": {}})
fetched = False
for t, cs in ciks.items():
    for c in cs:
        p = out / "companyfacts" / f"CIK{c:010d}.json"
        if args.force or not p.exists():
            fetched = True
            if not get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", p):
                cf.setdefault("missing", []).append({"ticker": t, "cik": c})
                continue
        cf["files"][p.name] = entry(p, ticker=t, cik=c)
if fetched or "retrieved_utc" not in cf:
    cf["retrieved_utc"] = now()

sb = man.setdefault("submissions", {"files": {}})
sb["missing_pages"] = []
if args.refresh_main:
    sb["files"] = {}
sb["start"] = args.submissions_start
copy = args.universe_name == "core"
if copy or args.fetch_submissions or args.refresh_main:
    sb["source"] = ("copied from " + args.ref_submissions + (", missing pages fetched" if args.fetch_submissions else ", missing pages left missing")) if copy else "fetched from https://data.sec.gov/submissions/"
    for t, cs in ciks.items():
        for c in cs:
            name = f"CIK{c:010d}.json"
            todo, seen = [name], set()
            while todo:
                n = todo.pop(0)
                seen.add(n)
                p = out / "submissions" / n
                how = sb["files"].get(n, {}).get("origin", "existing")
                redo = args.refresh_main
                if args.force or redo or not p.exists():
                    ref = Path(args.ref_submissions) / n
                    if copy and ref.exists() and not redo:
                        shutil.copyfile(ref, p)
                        how = "copied"
                    elif args.fetch_submissions or redo:
                        if not get(f"https://data.sec.gov/submissions/{n}", p):
                            sb["missing_pages"].append(n)
                            continue
                        how = "fetched"
                    else:
                        sb["missing_pages"].append(n)
                        continue
                    sb["files"][n] = entry(p, ticker=t, cik=c, origin=how)
                    if how == "copied":
                        assert sb["files"][n]["sha256"] == sha(ref)
                else:
                    sb["files"][n] = entry(p, ticker=t, cik=c, origin=how)
                if n == name:
                    pages = json.loads(p.read_bytes())["filings"]["files"]
                    todo += [f["name"] for f in pages if f["filingTo"] >= args.submissions_start and f["name"] not in seen]
    sb["retrieved_utc"] = now() if args.refresh_main or args.force else sb.get("retrieved_utc") or now()

man |= {
    "universe_name": args.universe_name,
    "universe_sha256": hashlib.sha256(Path(args.universe).read_bytes()).hexdigest(),
    "tickers": tickers,
    "ciks": ciks,
    "no_cik": no_cik,
    "versions": {k: version(k) for k in ["yfinance", "pandas", "pyarrow", "requests"]} | {"python": platform.python_version()},
    "values_basis": "SEC companyfacts values are as filed and not split adjusted. Yahoo eps_estimate and eps_reported are split adjusted to the retrieval date and rounded to 2 decimals.",
    "sec_user_agent": "read from secrets/sec_user_agent.txt at runtime, not stored",
    "params": {"fetch_submissions": args.fetch_submissions, "submissions_start": args.submissions_start}
}
mf.write_text(json.dumps(man, indent=2) + "\n")
print(f"manifest written, {len(cf['files'])} companyfacts files, {len(sb['files'])} submissions files, {len(sb['missing_pages'])} pages missing")
