import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import exchange_calendars as xc
import pandas as pd
import yfinance as yf

root = Path(__file__).resolve().parents[1]
# run by path, so the repo root is not on sys.path
sys.path.insert(0, str(root))
from pipeline.data import sessions

ap = argparse.ArgumentParser()
ap.add_argument("universe")
ap.add_argument("--out", default=str(root / "data" / "prices"))
ap.add_argument("--start", default="2014-01-01")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

out = Path(args.out)
tickers = sorted(set(Path(args.universe).read_text().split()))
files = ["raw.parquet", "closes.parquet"]
mf = out / "manifest.json"
if not args.force and all((out / f).exists() for f in files + ["manifest.json"]):
    old = json.loads(mf.read_text())
    if old["tickers"] == tickers and old["start"] == args.start:
        print(f"up to date, last session {old['last_date']} (use --force to refetch)")
        sys.exit(0)

now = datetime.now(timezone.utc)
cal = xc.get_calendar("XNYS")
last = cal.minute_to_session(cal.previous_close(pd.Timestamp(now)) - pd.Timedelta(minutes=1))
end = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
got = {}
for _ in range(5):
    todo = [t for t in tickers if t not in got]
    raw = yf.download(todo, start=args.start, end=end, auto_adjust=False, actions=True, group_by="ticker", threads=False, progress=False, timeout=30)
    for t in todo:
        # yahoo sometimes answers "possibly delisted" or times out for live tickers, so refetch those
        df = raw[t].dropna(subset=["Close"]) if t in raw.columns.get_level_values(0) else raw.iloc[:0]
        if len(df) and df.index.max() == last:
            got[t] = df.rename(columns=str.lower).rename(columns={"adj close": "adj_close", "stock splits": "splits"}).assign(ticker=t)
    if len(got) == len(tickers):
        break
    time.sleep(15)
if len(got) < len(tickers):
    raise SystemExit(f"no complete data for {[t for t in tickers if t not in got]}")
parts = [got[t] for t in tickers]
long = pd.concat(parts).rename_axis("date").reset_index()
long = long[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]]

idx = sessions(long["date"].min(), last)
off = ~long["date"].isin(idx)
print(f"rows on non-session dates dropped: {int(off.sum())}")
long = long[~off].sort_values(["date", "ticker"]).reset_index(drop=True)
closes = long.pivot(index="date", columns="ticker", values="adj_close").reindex(idx).astype("float64")

out.mkdir(parents=True, exist_ok=True)
long.to_parquet(out / "raw.parquet", index=False)
closes.to_parquet(out / "closes.parquet")

man = {
    "source": "Yahoo Finance via yfinance",
    "urls": ["https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"],
    "retrieved_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "versions": {k: version(k) for k in ["yfinance", "pandas", "pyarrow", "numpy", "exchange_calendars"]} | {"python": platform.python_version()},
    "revision": None,
    "params": {"interval": "1d", "auto_adjust": False, "actions": True, "start": args.start, "end_exclusive": end},
    "basis": "closes.parquet is adj_close (split and dividend adjusted, as of retrieval time). raw.parquet also has close (split adjusted only), dividends, splits.",
    "universe_sha256": hashlib.sha256(Path(args.universe).read_bytes()).hexdigest(),
    "tickers": tickers,
    "start": args.start,
    "first_date": str(closes.index[0].date()),
    "last_date": str(closes.index[-1].date()),
    "n_sessions": len(closes),
    "sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files}
}
mf.write_text(json.dumps(man, indent=2) + "\n")
print(f"wrote {len(closes)} sessions x {closes.shape[1]} tickers to {out}")
