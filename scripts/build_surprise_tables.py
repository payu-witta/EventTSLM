import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from surprise.tables import CONCEPTS, NY, accepted_ts, add_available, annual_fy, available_ts, build_consensus, build_fundamentals, drop_excluded

ap = argparse.ArgumentParser()
ap.add_argument("--universe-name", required=True)
ap.add_argument("--start", default="2007-01-01")
ap.add_argument("--exclude", nargs="*", default=[])
args = ap.parse_args()

out = root / "data" / "surprise" / args.universe_name
mf = out / "manifest.json"
man = json.loads(mf.read_text())
FILING_FORMS = ["10-Q", "10-K", "10-Q/A", "10-K/A", "8-K", "8-K/A"]
cnt = {}


def load_facts():
    rows = []
    for t, cs in man["ciks"].items():
        if t in args.exclude:
            continue
        for c in cs:
            d = json.loads((out / "companyfacts" / f"CIK{c:010d}.json").read_bytes())["facts"]
            for tax, names in (("us-gaap", CONCEPTS), ("dei", ["EntityCommonStockSharesOutstanding"])):
                for k in names:
                    for u, lst in d.get(tax, {}).get(k, {}).get("units", {}).items():
                        rows += [(c, t, tax, k, u, f.get("start"), f["end"], f["val"], f["accn"], f.get("fy"), f.get("fp"), f["form"], f["filed"], f.get("frame")) for f in lst]
    df = pd.DataFrame(rows, columns=["cik", "ticker", "taxonomy", "concept", "unit", "start", "end", "val", "accn", "fy", "fp", "form", "filed", "frame"])
    for c in ["start", "end", "filed"]:
        df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    df["val"] = df["val"].astype("float64")
    df["fy"] = df["fy"].astype("Int64")
    return df.sort_values(["ticker", "taxonomy", "concept", "end", "filed", "accn"]).reset_index(drop=True)


def load_filings():
    parts = []
    for n, e in man["submissions"]["files"].items():
        if e["ticker"] in args.exclude:
            continue
        j = json.loads((out / "submissions" / n).read_bytes())
        d = pd.DataFrame(j["filings"]["recent"] if "filings" in j else j)
        d = d[d["form"].isin(FILING_FORMS) & (d["filingDate"] >= args.start)]
        parts.append(d.assign(ticker=e["ticker"], cik=e["cik"]))
    df = pd.concat(parts).drop_duplicates(["ticker", "accessionNumber"]).reset_index(drop=True)
    df["filing_date"] = pd.to_datetime(df["filingDate"]).astype("datetime64[ns]")
    df["report_date"] = pd.to_datetime(df["reportDate"].where(df["reportDate"] != ""), errors="coerce").astype("datetime64[ns]")
    ev = pd.read_parquet(root / "data" / "events" / "events.parquet", columns=["accession", "accepted_at"])
    exact = ev.drop_duplicates("accession").set_index("accession")["accepted_at"]
    df["accepted_ts"], df["accept_rule"] = accepted_ts(df["acceptanceDateTime"], df["accessionNumber"], exact)
    ny, _ = accepted_ts(df["acceptanceDateTime"], df["accessionNumber"], exact.iloc[:0])
    df["json_as_ny_early"] = ny < df["accepted_ts"]
    df["available_ts"] = available_ts(df["accepted_ts"], df["filing_date"])
    df["items"] = df["items"].where(df["form"].str.startswith("8-K"), None)
    df = df.rename(columns={"accessionNumber": "accession"})
    cnt["filings"] = {"json_as_ny_earlier_than_index_page": int(df["json_as_ny_early"].sum())}
    assert not df["json_as_ny_early"].any()
    df = df[["ticker", "cik", "form", "accession", "filing_date", "report_date", "items", "accepted_ts", "available_ts", "accept_rule"]]
    return df.sort_values(["ticker", "filing_date", "accepted_ts", "accession"]).reset_index(drop=True)


facts = load_facts()
facts.to_parquet(out / "facts.parquet", index=False)
print("facts", facts.shape, flush=True)

filings = load_filings()
filings.to_parquet(out / "filings.parquet", index=False)
loc = filings["accepted_ts"].dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
cnt["filings"] |= {
    "accepted_ts_null": int(filings["accepted_ts"].isna().sum()),
    "accepted_local_date_after_filing_date": int((loc > filings["filing_date"]).sum()),
    "accepted_local_date_more_than_4d_before_filing_date": int(((filings["filing_date"] - loc).dt.days > 4).sum()),
    "by_rule": filings["accept_rule"].value_counts().to_dict(),
    "by_form": filings["form"].value_counts().to_dict(),
    "first_filing_date_min": str(filings["filing_date"].min().date()),
    "tickers_with_first_filing_after_2010": sorted(filings.groupby("ticker")["filing_date"].min().loc[lambda s: s > "2010-01-01"].index)
}
raw = pd.read_parquet(root / "data" / "surprise" / args.universe_name / "prices" / "raw.parquet", columns=["date", "ticker", "splits"])
splits = {t: list(g["date"]) for t, g in raw[raw["splits"] > 0].groupby("ticker")}
fund, c = build_fundamentals(facts, splits)
cnt["fundamentals"] = c
fund = add_available(fund, filings)
fund.to_parquet(out / "fundamentals.parquet", index=False)
print("fundamentals", fund.shape, flush=True)

yahoo = drop_excluded(pd.read_parquet(out / "earnings_yahoo.parquet"), args.exclude)
fetch_date = man["yahoo"]["retrieved_utc_start"][:10]
cons, c = build_consensus(yahoo, fund, filings, fetch_date, annual_fy(facts))
cnt["consensus"] = c
cons.to_parquet(out / "consensus.parquet", index=False)
print("consensus", cons.shape, flush=True)

names = ["facts", "filings", "fundamentals", "consensus"]
man["tables"] = {
    "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "versions": {k: version(k) for k in ["pandas", "pyarrow", "numpy"]} | {"python": platform.python_version()},
    "fetch_date_used": fetch_date,
    "excluded": args.exclude,
    "files": {n + ".parquet": {"sha256": hashlib.sha256((out / (n + ".parquet")).read_bytes()).hexdigest(), "rows": len(pd.read_parquet(out / (n + ".parquet")))} for n in names},
    "counts": cnt,
    "rules": {
        "first_filed": "per (ticker, item, period_end, duration class) smallest filed, ties prefer original form over /A then concept priority then accn",
        "forms": "facts from 10-K, 10-Q and their /A forms only, 8-K, DEF 14A and PRE 14A facts are kept in facts.parquet but excluded from fundamentals",
        "stray": "quarter rows whose first-filed form is a 10-K filed more than 120 days after period_end are dropped",
        "q4": "direct when the 10-K carries the quarter, else annual minus nine-month YTD (weighted by duration for shares_diluted, refused when annual and YTD differ by more than 2x in level), refused when a Yahoo split falls between the YTD end and the annual filed date",
        "shares_out": "dei cover-page value mapped to the latest period_end within 60 days before the cover date",
        "debt": "DebtCurrent plus LongTermDebtNoncurrent, else LongTermDebt, filed is the later of the two",
        "available_ts": "filings.available_ts of the accn (max of accepted_ts and filing_date 06:00 ET), else filed date 17:30 ET as UTC, avail_rule says which",
        "accepted_ts": "accession in data/events/events.parquet: its accepted_at (EDGAR index page time), rule index_page. Otherwise the JSON acceptanceDateTime with the Z dropped, read as a New York wall clock and converted to UTC, rule json_as_ny, never earlier than the truth under either JSON convention (UTC or UTC plus offset)",
        "values_basis": "fundamentals values are as filed, not split adjusted. consensus eps are Yahoo values, split adjusted to the retrieval date",
        "consensus_announce_ts": "earliest Item 2.02 8-K (form 8-K) with filing_date in [announce_date - 1d, announce_date + 2d], else announce_date 23:59 ET"
    }
}
mf.write_text(json.dumps(man, indent=2) + "\n")
print("manifest updated")
