import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yfinance as yf

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from pipeline.data import sessions

ap = argparse.ArgumentParser()
ap.add_argument("--prices", default=str(root / "data" / "prices" / "raw.parquet"))
ap.add_argument("--out", default=str(root / "data" / "prices" / "external"))
ap.add_argument("--start", default="2013-12-01")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

out = Path(args.out)
series = {"vix": "^VIX", "gspc": "^GSPC"}
files = [f"{k}.parquet" for k in series]
mf = out / "manifest.json"
dates = pd.read_parquet(args.prices, columns=["date"])["date"]
last = dates.max()
end = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
if not args.force and all((out / f).exists() for f in files + ["manifest.json"]):
    old = json.loads(mf.read_text())
    if old["params"]["start"] == args.start and old["params"]["end_exclusive"] == end:
        print(f"up to date, last session {old['last_date']} (use --force to refetch)")
        sys.exit(0)

now = datetime.now(timezone.utc)
idx = sessions(dates.min(), last)
cols = ["open", "high", "low", "close", "volume"]
got = {}
for name, sym in series.items():
    for _ in range(5):
        raw = yf.download(sym, start=args.start, end=end, auto_adjust=False, actions=False, progress=False, timeout=30)
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.droplevel(1, axis=1)
        df = raw.rename(columns=str.lower).dropna(subset=["close"])
        if len(df) and df.index.max() == last:
            break
        time.sleep(15)
    else:
        raise SystemExit(f"no complete data for {sym}")
    df.index = df.index.as_unit("ns").rename("date")
    off = ~df.index.isin(sessions(df.index.min(), last))
    print(f"{sym}: rows on non-session dates dropped: {int(off.sum())}")
    keep = cols if name == "gspc" else cols[:4]
    got[name] = df.loc[~off, keep].astype("float64").reset_index()

out.mkdir(parents=True, exist_ok=True)
for name, df in got.items():
    df.to_parquet(out / f"{name}.parquet", index=False)

man = {
    "source": "Yahoo Finance via yfinance",
    "urls": ["https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"],
    "retrieved_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "versions": {k: version(k) for k in ["yfinance", "pandas", "pyarrow", "numpy", "exchange_calendars"]} | {"python": platform.python_version()},
    "params": {"symbols": list(series.values()), "interval": "1d", "auto_adjust": False, "actions": False, "start": args.start, "end_exclusive": end},
    "first_date": str(min(df["date"].min() for df in got.values()).date()),
    "last_date": str(max(df["date"].max() for df in got.values()).date()),
    "files": {
        f"{k}.parquet": {
            "first_date": str(df["date"].min().date()),
            "last_date": str(df["date"].max().date()),
            "rows": len(df),
            "missing_vs_equity_sessions": int((~idx.isin(df["date"])).sum()),
            "sha256": hashlib.sha256((out / f"{k}.parquet").read_bytes()).hexdigest()
        }
        for k, df in got.items()
    }
}
mf.write_text(json.dumps(man, indent=2) + "\n")
for k, v in man["files"].items():
    print(f"wrote {k}: {v['rows']} rows, {v['first_date']} to {v['last_date']}, {v['missing_vs_equity_sessions']} equity sessions missing")
