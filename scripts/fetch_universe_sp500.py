import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

root = Path(__file__).resolve().parents[1]
out = root / "data" / "surprise" / "sp500"
wiki_url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
sec_url = "https://www.sec.gov/files/company_tickers.json"
wiki_ua = "EventTSLM research, contact via GitHub payu-witta"
cols = ["Symbol", "Security", "GICS Sector", "GICS Sub-Industry", "Headquarters Location", "Date added", "CIK", "Founded"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cik_int(x):
    x = str(x).strip()
    return int(x) if x.isdigit() else None


out.mkdir(parents=True, exist_ok=True)
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
r = requests.get(wiki_url, headers={"User-Agent": wiki_ua}, timeout=60)
r.raise_for_status()
html_path = out / "wikipedia_sp500.html"
html_path.write_bytes(r.content)
m = re.search(r'"wgRevisionId":(\d+)', r.text)
rev = int(m.group(1)) if m else None

soup = BeautifulSoup(r.content, "lxml")
table = soup.find("table", id="constituents")
rows = []
for tr in table.find_all("tr")[1:]:
    tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
    if len(tds) == len(cols):
        rows.append(tds)
df = pd.DataFrame(rows, columns=cols)
df["Symbol"] = df["Symbol"].str.strip()
df["yahoo_symbol"] = df["Symbol"].str.replace(".", "-", regex=False)
df["sec_cik_wiki"] = df["CIK"].map(cik_int).astype("Int64")

sec_ua = (root / "secrets" / "sec_user_agent.txt").read_text().strip()
sr = requests.get(sec_url, headers={"User-Agent": sec_ua}, timeout=60)
sr.raise_for_status()
sec = {v["ticker"].upper(): int(v["cik_str"]) for v in sr.json().values()}
df["sec_cik_json"] = df["yahoo_symbol"].str.upper().map(sec).astype("Int64")
both = df["sec_cik_wiki"].notna() & df["sec_cik_json"].notna()
df["cik_differs"] = both & (df["sec_cik_wiki"] != df["sec_cik_json"])
df["cik_missing_one"] = df["sec_cik_wiki"].isna() ^ df["sec_cik_json"].isna()
df["cik"] = df["sec_cik_wiki"].fillna(df["sec_cik_json"]).astype("Int64")
df["date_added_dt"] = pd.to_datetime(df["Date added"].str.extract(r"(\d{4}-\d{2}-\d{2})")[0], errors="coerce")
pq = out / "constituents.parquet"
df.to_parquet(pq, index=False)

core = set((root / "configs" / "universe.txt").read_text().split())
in_core = df["yahoo_symbol"].isin(core)
no_cik = df["cik"].isna()
keep = df[~in_core & ~no_cik]
syms = sorted(keep["yahoo_symbol"])
(out / "universe.txt").write_text("\n".join(syms) + "\n")

manifest = {
    "wikipedia_url": wiki_url,
    "sec_url": sec_url,
    "retrieved_utc": now,
    "wikipedia_revision_id": rev,
    "html_sha256": sha(html_path),
    "parquet_sha256": sha(pq),
    "n_constituents": len(df),
    "n_core_excluded": int(in_core.sum()),
    "n_no_cik_excluded": int((~in_core & no_cik).sum()),
    "n_universe": len(syms),
    "core_missing_from_wikipedia": sorted(core - set(df["yahoo_symbol"])),
    "excluded_core": sorted(df.loc[in_core, "yahoo_symbol"]),
    "excluded_no_cik": sorted(df.loc[~in_core & no_cik, "yahoo_symbol"]),
    "excluded_reasons": {"core": "in configs/universe.txt, handled separately", "no_cik": "no CIK from Wikipedia or SEC company_tickers.json"}
}
(out / "universe_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k: v for k, v in manifest.items() if not k.startswith("excluded_") or k == "excluded_no_cik"}, indent=2))
