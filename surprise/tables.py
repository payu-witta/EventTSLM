from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
T0600 = pd.Timedelta(hours=6)
T1730 = pd.Timedelta(hours=17, minutes=30)
T2359 = pd.Timedelta(hours=23, minutes=59)
FORMS = ["10-K", "10-K/A", "10-Q", "10-Q/A"]
ITEMS = {
    "eps_diluted": ("flow", "USD/shares", ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"], "fallback"),
    "net_income": ("flow", "USD", ["NetIncomeLoss"], "fallback"),
    "revenue": ("flow", "USD", ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"], "first"),
    "operating_income": ("flow", "USD", ["OperatingIncomeLoss"], "fallback"),
    "gross_profit": ("flow", "USD", ["GrossProfit"], "fallback"),
    "dps": ("flow", "USD/shares", ["CommonStockDividendsPerShareDeclared"], "fallback"),
    "shares_diluted": ("flow", "shares", ["WeightedAverageNumberOfDilutedSharesOutstanding"], "fallback"),
    "assets": ("instant", "USD", ["Assets"], "fallback"),
    "equity": ("instant", "USD", ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "fallback")
}
CONCEPTS = sorted({c for v in ITEMS.values() for c in v[2]} | {"DebtCurrent", "LongTermDebtNoncurrent", "LongTermDebt"})
COLS = ["ticker", "period_end", "item", "value", "filed", "accn", "form", "derived"]


def drop_excluded(df, ex):
    return df[~df["ticker"].isin(ex)].reset_index(drop=True)


def at_ny(d, delta):
    return (d + delta).dt.tz_localize(NY).dt.tz_convert("UTC").dt.as_unit("ns")


def first_filed(df, keys):
    s = df.assign(amend=df["form"].str.endswith("/A"))
    if "prio" not in s:
        s["prio"] = 0
    s = s.sort_values(["filed", "amend", "prio", "accn"], kind="stable")
    return s.drop_duplicates(keys).drop(columns="amend")


def dur_class(start, end):
    d = (end - start).dt.days
    return pd.Series(np.select([(d > 60) & (d <= 125), (d >= 240) & (d <= 300), (d >= 340) & (d <= 380)], ["q", "y9", "a"], ""), index=d.index)


def is_stray(df):
    return df["form"].isin(["10-K", "10-K/A"]) & ((df["filed"] - df["end"]).dt.days > 120)


def derive_q4(ann, ytd, splits, weighted=("shares_diluted",)):
    m = ann.merge(ytd, on=["ticker", "item"], suffixes=("", "_y"))
    near = ((m["end"] - m["end_y"]).dt.days.between(60, 125)) & ((m["start"] - m["start_y"]).abs() <= pd.Timedelta(days=7))
    m = m[near].sort_values("end_y").drop_duplicates(["ticker", "item", "end"], keep="last")
    n_none = len(ann) - len(m)
    cut = np.array([any(e < s <= f for s in splits.get(t, [])) for t, e, f in zip(m["ticker"], m["end_y"], m["filed"])], dtype=bool)
    m = m[~cut]
    ratio = m["val"] / m["val_y"]
    scale = m["item"].isin(weighted).to_numpy() & ~((ratio >= 0.5) & (ratio <= 2)).to_numpy()
    m = m[~scale]
    da = (m["end"] - m["start"]).dt.days
    dy = (m["end_y"] - m["start_y"]).dt.days
    val = np.where(m["item"].isin(weighted), (m["val"] * da - m["val_y"] * dy) / (da - dy), m["val"] - m["val_y"])
    out = pd.DataFrame({"ticker": m["ticker"], "period_end": m["end"], "item": m["item"], "value": np.round(val, 6), "filed": m["filed"], "accn": m["accn"], "form": m["form"], "derived": True})
    return out, int(cut.sum()), n_none, int(scale.sum())


def accepted_ts(s, accession, exact):
    j = pd.to_datetime(s.str.rstrip("Z"), errors="coerce").astype("datetime64[ns]")
    ny = j.dt.tz_localize(NY, ambiguous=False, nonexistent="shift_forward").dt.tz_convert("UTC").dt.as_unit("ns")
    ex = exact.reindex(accession.to_numpy()).set_axis(s.index)
    hit = ex.notna()
    return ny.where(~hit, ex), pd.Series(np.where(hit, "index_page", "json_as_ny"), index=s.index)


def available_ts(accepted, filing_date):
    floor = at_ny(filing_date, T0600)
    return accepted.where(accepted >= floor, floor)


def align_period(dates, ends, days=120, strict=True):
    e = np.sort(np.asarray(ends, dtype="datetime64[ns]"))
    d = np.asarray(dates, dtype="datetime64[ns]")
    if len(e) == 0:
        return pd.DatetimeIndex(np.full(len(d), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"))
    i = e.searchsorted(d, side="left" if strict else "right") - 1
    pe = e[np.maximum(i, 0)]
    ok = (i >= 0) & ((d - pe) <= np.timedelta64(days, "D"))
    return pd.DatetimeIndex(np.where(ok, pe, np.datetime64("NaT", "ns")))


def match_8k(dates, f):
    f = f[(f["form"] == "8-K") & f["items"].fillna("").str.split(",").map(lambda x: "2.02" in x)]
    fd = f["filing_date"]
    out = []
    for d in dates:
        w = f[(fd >= d - pd.Timedelta(days=1)) & (fd <= d + pd.Timedelta(days=2))]
        out.append(w["available_ts"].idxmin() if len(w) else None)
    return out


def annual_fy(facts):
    d = dur_class(facts["start"], facts["end"])
    a = facts[(facts["form"] == "10-K") & (d == "a") & ((facts["filed"] - facts["end"]).dt.days <= 120) & facts["fy"].notna()]
    return a.drop_duplicates(["ticker", "end"])[["ticker", "end", "fy"]]


def fy_fp(ends, ann):
    x = ann["end"] - pd.Timedelta(days=10)
    g = ann.assign(m=x.dt.month, off=ann["fy"] - x.dt.year).groupby("ticker")
    mon = g["m"].agg(lambda s: s.mode().iloc[0])
    off = g["off"].agg(lambda s: s.mode().iloc[0])
    x = ends["end"] - pd.Timedelta(days=10)
    m = ends["ticker"].map(mon).astype("float64")
    mo = x.dt.month.astype("float64")
    fy = x.dt.year.astype("float64") + (mo > m) + ends["ticker"].map(off).astype("float64")
    q = ((mo - m - 1) % 12) // 3 + 1
    return fy.astype("Int64"), "Q" + q.astype("Int64").astype("string")


def build_fundamentals(facts, splits):
    cnt = {"facts_rows_8k": int((facts["form"] == "8-K").sum()), "facts_rows_other_forms": int((~facts["form"].isin(FORMS + ["8-K"])).sum())}
    f = facts[facts["form"].isin(FORMS)]
    parts = []
    for item, (kind, unit, cons, mode) in ITEMS.items():
        prio = {c: i for i, c in enumerate(cons)}
        g = f[f["concept"].isin(prio) & (f["unit"] == unit)].copy()
        g["item"] = item
        g["prio"] = g["concept"].map(prio)
        g["cls"] = dur_class(g["start"], g["end"]) if kind == "flow" else np.where(g["start"].isna(), "i", "")
        g = g[g["cls"] != ""]
        if mode == "fallback":
            g = g[g["prio"] == g.groupby(["ticker", "end", "cls"])["prio"].transform("min")]
        ff = first_filed(g, ["ticker", "item", "end", "cls"])
        if kind == "instant":
            parts.append(ff.assign(period_end=ff["end"], value=ff["val"], derived=False)[COLS])
            continue
        q = ff[ff["cls"] == "q"]
        stray = is_stray(q)
        cnt[f"stray_{item}"] = int(stray.sum())
        q = q[~stray]
        parts.append(q.assign(period_end=q["end"], value=q["val"], derived=False)[COLS])
        have = set(zip(q["ticker"], q["end"]))
        ann = ff[(ff["cls"] == "a") & np.array([k not in have for k in zip(ff["ticker"], ff["end"])], dtype=bool)]
        d, n_split, n_no, n_scale = derive_q4(ann, ff[ff["cls"] == "y9"], splits)
        cnt[f"q4_derived_{item}"] = len(d)
        cnt[f"q4_direct_{item}"] = int(((q["form"].isin(["10-K", "10-K/A"]))).sum())
        cnt[f"q4_refused_split_{item}"] = n_split
        cnt[f"q4_no_ytd_{item}"] = n_no
        cnt[f"q4_refused_scale_{item}"] = n_scale
        parts.append(d[COLS])
    inst = lambda c: first_filed(f[(f["concept"] == c) & (f["unit"] == "USD") & f["start"].isna()].assign(item="debt"), ["ticker", "end"])
    dc, ln, lt = inst("DebtCurrent"), inst("LongTermDebtNoncurrent"), inst("LongTermDebt")
    both = dc.merge(ln, on=["ticker", "end"], suffixes=("", "_n"))
    later = both["filed_n"] > both["filed"]
    both["val"] = both["val"] + both["val_n"]
    for c in ["filed", "accn", "form"]:
        both[c] = both[c].where(~later, both[c + "_n"])
    lt = lt[[k not in set(zip(both["ticker"], both["end"])) for k in zip(lt["ticker"], lt["end"])]]
    debt = pd.concat([both, lt])
    parts.append(debt.assign(period_end=debt["end"], value=debt["val"], derived=False)[COLS])
    out = pd.concat(parts, ignore_index=True)
    sh = f[(f["concept"] == "EntityCommonStockSharesOutstanding") & (f["taxonomy"] == "dei")]
    rows = []
    for t, g in sh.groupby("ticker"):
        p = align_period(g["end"], out.loc[out["ticker"] == t, "period_end"].unique(), days=60, strict=False)
        rows.append(g.assign(period_end=p))
    sh = pd.concat(rows) if rows else sh.assign(period_end=pd.NaT)
    cnt["shares_out_unmapped"] = int(sh["period_end"].isna().sum())
    sh = first_filed(sh[sh["period_end"].notna()].assign(item="shares_out"), ["ticker", "period_end"])
    out = pd.concat([out, sh.assign(value=sh["val"], derived=False)[COLS]], ignore_index=True)
    out["period_end"] = out["period_end"].astype("datetime64[ns]")
    out["filed"] = out["filed"].astype("datetime64[ns]")
    out["value"] = out["value"].astype("float64")
    out["derived"] = out["derived"].astype(bool)
    return out.sort_values(["ticker", "item", "period_end"]).reset_index(drop=True), cnt


def add_available(fund, filings):
    av = filings.drop_duplicates("accession").set_index("accession")["available_ts"]
    ts = fund["accn"].map(av)
    fb = at_ny(fund["filed"], T1730)
    out = fund.copy()
    out["available_ts"] = ts.where(ts.notna(), fb).astype("datetime64[ns, UTC]")
    out["avail_rule"] = np.where(ts.notna(), "accepted", "filed_1730")
    return out


def build_consensus(yahoo, fund, filings, fetch_date, ann):
    y = yahoo.copy()
    y["announce_date"] = y["earnings_date"].dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    cnt = {"yahoo_rows": len(y)}
    ok = y["eps_estimate"].notna() & y["eps_reported"].notna()
    cnt["dropped_missing_estimate_or_reported"] = int((~ok).sum())
    y = y[ok]
    late = y["announce_date"] >= pd.Timestamp(fetch_date)
    cnt["dropped_not_before_fetch_date"] = int(late.sum())
    y = y[~late].sort_values(["ticker", "announce_date"], kind="stable").reset_index(drop=True)
    pe = pd.Series(pd.NaT, index=y.index, dtype="datetime64[ns]")
    ts = pd.Series(pd.NaT, index=y.index, dtype="datetime64[ns, UTC]")
    for t, g in y.groupby("ticker"):
        pe[g.index] = align_period(g["announce_date"], fund.loc[fund["ticker"] == t, "period_end"].unique())
        fl = filings[filings["ticker"] == t]
        for i, x in zip(g.index, match_8k(g["announce_date"], fl)):
            if x is not None:
                ts[i] = fl.loc[x, "available_ts"]
    y["announce_source"] = np.where(ts.notna(), "sec_8k", "yahoo_eod")
    y["announce_ts"] = ts.where(ts.notna(), at_ny(y["announce_date"], T2359))
    y["period_end"] = pe
    cnt["period_end_null"] = int(pe.isna().sum())
    dup = y["period_end"].notna() & y.duplicated(["ticker", "period_end"], keep="first")
    cnt["duplicate_quarters_dropped"] = int(dup.sum())
    y = y[~dup].reset_index(drop=True)
    y["fy"], y["fp"] = fy_fp(y.rename(columns={"period_end": "end"}), ann)
    y["eps_actual"] = y["eps_reported"]
    y["eps_consensus"] = y["eps_estimate"]
    y["surprise_raw"] = (y["eps_actual"] - y["eps_consensus"]).round(4)
    y["align_days"] = (y["announce_date"] - y["period_end"]).dt.days.astype("Int64")
    cols = ["ticker", "announce_date", "announce_ts", "announce_source", "eps_actual", "eps_consensus", "surprise_raw", "period_end", "fy", "fp", "align_days"]
    return y[cols], cnt
