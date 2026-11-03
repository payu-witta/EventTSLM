import numpy as np
import pandas as pd

from surprise.tables import accepted_ts, add_available, align_period, available_ts, build_consensus, build_fundamentals, derive_q4, drop_excluded, first_filed, fy_fp, match_8k

TS = pd.Timestamp


def fact(concept, start, end, val, filed, accn, form="10-Q", unit="USD/shares", ticker="AAA", taxonomy="us-gaap"):
    return {"cik": 1, "ticker": ticker, "taxonomy": taxonomy, "concept": concept, "unit": unit, "start": TS(start) if start else pd.NaT, "end": TS(end), "val": val, "accn": accn, "fy": 2024, "fp": "Q1", "form": form, "filed": TS(filed), "frame": None}


def facts_of(rows):
    return pd.DataFrame(rows).astype({"start": "datetime64[ns]", "end": "datetime64[ns]", "filed": "datetime64[ns]"})


def test_first_filed_earliest_wins():
    df = pd.DataFrame({"k": ["a", "a", "a"], "val": [1.0, 2.0, 3.0], "filed": pd.to_datetime(["2024-05-03", "2025-05-02", "2024-05-10"]), "form": ["10-Q"] * 3, "accn": ["x", "y", "z"]})
    assert first_filed(df, ["k"])["val"].tolist() == [1.0]


def test_first_filed_amendment_loses_tie():
    df = pd.DataFrame({"k": ["a", "a"], "val": [9.0, 1.0], "filed": pd.to_datetime(["2024-05-03", "2024-05-03"]), "form": ["10-Q/A", "10-Q"], "accn": ["a1", "z9"]})
    r = first_filed(df, ["k"])
    assert r["val"].tolist() == [1.0]
    assert r["form"].tolist() == ["10-Q"]


def test_first_filed_amendment_wins_if_earlier():
    df = pd.DataFrame({"k": ["a", "a"], "val": [9.0, 1.0], "filed": pd.to_datetime(["2024-05-01", "2024-05-03"]), "form": ["10-Q/A", "10-Q"], "accn": ["a1", "z9"]})
    assert first_filed(df, ["k"])["val"].tolist() == [9.0]


def yearly(item="eps_diluted", annual=6.08, ytd=4.52, a_filed="2024-11-01"):
    ann = pd.DataFrame([{"ticker": "AAA", "item": item, "start": TS("2023-10-01"), "end": TS("2024-09-28"), "val": annual, "filed": TS(a_filed), "accn": "K1", "form": "10-K"}])
    y = pd.DataFrame([{"ticker": "AAA", "item": item, "start": TS("2023-10-01"), "end": TS("2024-06-29"), "val": ytd, "filed": TS("2024-08-02"), "accn": "Q3", "form": "10-Q"}])
    return ann, y


def test_q4_annual_minus_nine_month_ytd():
    ann, y = yearly()
    d, n_split, n_none, n_scale = derive_q4(ann, y, {})
    assert d["value"].round(4).tolist() == [1.56]
    assert d["derived"].tolist() == [True]
    assert d[["accn", "form", "filed", "period_end"]].iloc[0].tolist() == ["K1", "10-K", TS("2024-11-01"), TS("2024-09-28")]
    assert (n_split, n_none, n_scale) == (0, 0, 0)


def test_q4_refused_across_split():
    ann, y = yearly()
    d, n_split, n_none, n_scale = derive_q4(ann, y, {"AAA": [TS("2024-08-15")]})
    assert len(d) == 0
    assert n_split == 1


def test_q4_split_outside_window_is_ignored():
    ann, y = yearly()
    assert len(derive_q4(ann, y, {"AAA": [TS("2024-06-29")]})[0]) == 1
    assert len(derive_q4(ann, y, {"AAA": [TS("2024-11-02")]})[0]) == 1
    assert len(derive_q4(ann, y, {"AAA": [TS("2024-11-01")]})[0]) == 0


def test_q4_no_ytd_counts_missing():
    ann, y = yearly()
    d, n_split, n_none, n_scale = derive_q4(ann, y.assign(ticker="BBB"), {})
    assert len(d) == 0
    assert n_none == 1


def test_q4_shares_weighted_by_duration():
    ann, y = yearly("shares_diluted", annual=100.0, ytd=100.0)
    d, _, _, _ = derive_q4(ann, y, {})
    assert abs(d["value"].iloc[0] - 100.0) < 1e-9


def test_q4_shares_scale_mismatch_is_refused():
    ann, y = yearly("shares_diluted", annual=732.3, ytd=733800000.0)
    d, _, _, n_scale = derive_q4(ann, y, {})
    assert len(d) == 0
    assert n_scale == 1


def toy_facts():
    rows = [
        fact("EarningsPerShareDiluted", "2023-10-01", "2023-12-30", 1.0, "2024-02-01", "Q1"),
        fact("EarningsPerShareDiluted", "2023-12-31", "2024-03-30", 1.5, "2024-05-03", "Q2"),
        fact("EarningsPerShareDiluted", "2023-10-01", "2024-03-30", 2.5, "2024-05-03", "Q2"),
        fact("EarningsPerShareDiluted", "2024-03-31", "2024-06-29", 1.2, "2024-08-02", "Q3"),
        fact("EarningsPerShareDiluted", "2023-10-01", "2024-06-29", 3.7, "2024-08-02", "Q3"),
        fact("EarningsPerShareDiluted", "2023-10-01", "2024-09-28", 5.0, "2024-11-01", "K1", form="10-K"),
        fact("EarningsPerShareDiluted", "2023-12-31", "2024-03-30", 1.51, "2025-05-02", "Q2b"),
        fact("EarningsPerShareDiluted", "2023-12-31", "2024-03-30", 1.60, "2024-04-01", "R8", form="8-K"),
        fact("EarningsPerShareDiluted", "2023-07-02", "2023-09-30", 0.9, "2025-11-01", "K2", form="10-K"),
        fact("Assets", None, "2024-03-30", 1000.0, "2024-05-03", "Q2", unit="USD"),
        fact("EntityCommonStockSharesOutstanding", None, "2024-04-20", 50.0, "2024-05-03", "Q2", unit="shares", taxonomy="dei")
    ]
    return facts_of(rows)


def test_fundamentals_first_filed_q4_and_exclusions():
    fund, cnt = build_fundamentals(toy_facts(), {})
    e = fund[fund["item"] == "eps_diluted"].set_index("period_end")
    assert e.loc[TS("2024-03-30"), "value"] == 1.5
    assert e.loc[TS("2024-03-30"), "accn"] == "Q2"
    assert not e.loc[TS("2024-03-30"), "derived"]
    assert TS("2023-09-30") not in e.index
    assert cnt["stray_eps_diluted"] == 1
    assert cnt["facts_rows_8k"] == 1
    q4 = e.loc[TS("2024-09-28")]
    assert q4["derived"] and q4["accn"] == "K1" and q4["form"] == "10-K"
    assert round(q4["value"], 4) == 1.3


def test_fundamentals_shares_out_maps_to_period_end():
    fund, cnt = build_fundamentals(toy_facts(), {})
    s = fund[fund["item"] == "shares_out"]
    assert s["period_end"].tolist() == [TS("2024-03-30")]
    assert s["value"].tolist() == [50.0]


def test_fundamentals_split_leaves_q4_missing():
    fund, cnt = build_fundamentals(toy_facts(), {"AAA": [TS("2024-09-01")]})
    assert TS("2024-09-28") not in set(fund.loc[fund["item"] == "eps_diluted", "period_end"])
    assert cnt["q4_refused_split_eps_diluted"] == 1


def test_fundamentals_basic_and_diluted_fallback():
    rows = [fact("EarningsPerShareBasicAndDiluted", "2023-12-31", "2024-03-30", 0.7, "2024-05-03", "Q2")]
    fund, _ = build_fundamentals(facts_of(rows), {})
    assert fund[fund["item"] == "eps_diluted"]["value"].tolist() == [0.7]


def test_fundamentals_keeps_12_and_16_week_quarters():
    rows = [
        fact("EarningsPerShareDiluted", "2023-09-04", "2023-11-26", 1.0, "2023-12-20", "Q1"),
        fact("EarningsPerShareDiluted", "2024-05-13", "2024-09-01", 2.0, "2024-10-10", "K1", form="10-K")
    ]
    fund, cnt = build_fundamentals(facts_of(rows), {})
    assert sorted(fund["period_end"]) == [TS("2023-11-26"), TS("2024-09-01")]
    assert cnt["stray_eps_diluted"] == 0


def no_exact():
    return pd.Series([], index=pd.Index([], name="accession"), dtype="datetime64[ns, UTC]")


def test_accepted_ts_json_as_ny_winter():
    ts, rule = accepted_ts(pd.Series(["2014-01-28T02:31:33.000Z"]), pd.Series(["a"]), no_exact())
    assert ts.iloc[0] == TS("2014-01-28 07:31:33", tz="UTC")
    assert rule.iloc[0] == "json_as_ny"


def test_accepted_ts_json_as_ny_summer():
    ts, _ = accepted_ts(pd.Series(["2023-06-02T00:31:33.000Z"]), pd.Series(["a"]), no_exact())
    assert ts.iloc[0] == TS("2023-06-02 04:31:33", tz="UTC")


def test_accepted_ts_never_earlier_than_either_json_convention():
    s = pd.Series(["2012-10-18T11:15:35.000Z", "2014-01-28T02:31:33.000Z", "2023-06-02T00:31:33.000Z"])
    ts, _ = accepted_ts(s, pd.Series(["a", "b", "c"]), no_exact())
    j = pd.to_datetime(s.str.rstrip("Z")).dt.tz_localize("UTC")
    offset = pd.Series([pd.Timedelta(hours=4), pd.Timedelta(hours=5), pd.Timedelta(hours=4)])
    assert (ts >= j).all()
    assert (ts >= j - offset).all()


def test_accepted_ts_uses_index_page_time_when_known():
    exact = pd.Series([TS("2012-10-18 11:15:35", tz="UTC")], index=pd.Index(["x"], name="accession"))
    ts, rule = accepted_ts(pd.Series(["2012-10-18T11:15:35.000Z", "2012-10-18T11:15:35.000Z"]), pd.Series(["x", "y"]), exact)
    assert ts.iloc[0] == TS("2012-10-18 11:15:35", tz="UTC")
    assert ts.iloc[1] == TS("2012-10-18 15:15:35", tz="UTC")
    assert rule.tolist() == ["index_page", "json_as_ny"]


def test_available_ts_after_1730_moves_to_next_day_open():
    acc = pd.Series([TS("2024-05-06 22:30:00", tz="UTC"), TS("2024-05-07 20:30:00", tz="UTC")])
    fd = pd.Series(pd.to_datetime(["2024-05-07", "2024-05-07"]))
    r = available_ts(acc, fd)
    assert r.iloc[0] == TS("2024-05-07 10:00:00", tz="UTC")
    assert r.iloc[1] == TS("2024-05-07 20:30:00", tz="UTC")


def test_available_ts_falls_back_to_filed_1730():
    fund = pd.DataFrame({"accn": ["A", "B"], "filed": pd.to_datetime(["2024-05-03", "2024-01-05"])})
    fl = pd.DataFrame({"accession": ["A"], "available_ts": [TS("2024-05-03 13:00:00", tz="UTC")]})
    r = add_available(fund, fl)
    assert r["available_ts"].tolist() == [TS("2024-05-03 13:00:00", tz="UTC"), TS("2024-01-05 22:30:00", tz="UTC")]
    assert r["avail_rule"].tolist() == ["accepted", "filed_1730"]


def test_align_period_window_is_120_days_and_strict():
    ends = pd.to_datetime(["2024-03-30", "2023-12-30"])
    d = pd.to_datetime(["2024-05-02", "2024-07-28", "2024-07-29", "2024-03-30", "2023-01-01"])
    r = align_period(d, ends)
    assert r[0] == TS("2024-03-30")
    assert r[1] == TS("2024-03-30")
    assert pd.isna(r[2])
    assert r[3] == TS("2023-12-30")
    assert pd.isna(r[4])


def test_align_period_empty_ends():
    assert align_period(pd.to_datetime(["2024-05-02"]), []).isna().all()


def f8(rows):
    return pd.DataFrame(rows, columns=["form", "items", "filing_date", "available_ts", "accession"]).astype({"filing_date": "datetime64[ns]"})


def test_match_8k_window_and_earliest_item_202():
    f = f8([
        ("8-K", "2.02,9.01", TS("2024-05-01"), TS("2024-05-01 20:30", tz="UTC"), "early"),
        ("8-K", "2.02,9.01", TS("2024-05-03"), TS("2024-05-03 20:30", tz="UTC"), "later"),
        ("8-K", "5.02", TS("2024-05-02"), TS("2024-05-02 14:00", tz="UTC"), "other"),
        ("8-K/A", "2.02", TS("2024-05-02"), TS("2024-05-02 12:00", tz="UTC"), "amend"),
        ("8-K", "2.02", TS("2024-05-05"), TS("2024-05-05 20:30", tz="UTC"), "outside")
    ])
    r = match_8k(pd.to_datetime(["2024-05-02", "2024-05-04", "2024-06-30"]), f)
    assert [f.loc[x, "accession"] if x is not None else None for x in r] == ["early", "later", None]


def test_consensus_sources_and_period_alignment():
    yahoo = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "AAA"],
        "earnings_date": pd.to_datetime(["2024-05-02 16:00", "2024-08-01 16:00", "2024-08-02 07:00", "2026-12-01 16:00"]).tz_localize("America/New_York"),
        "eps_estimate": [1.4, 1.2, 1.3, 1.0],
        "eps_reported": [1.53, 1.3, 1.4, np.nan]
    })
    fund = pd.DataFrame({"ticker": "AAA", "period_end": pd.to_datetime(["2024-03-30", "2024-06-29"]), "item": "assets", "value": 1.0, "filed": pd.to_datetime(["2024-05-03", "2024-08-02"]), "accn": "x", "form": "10-Q", "derived": False})
    fl = pd.DataFrame({"ticker": "AAA", "form": "8-K", "items": "2.02,9.01", "filing_date": pd.to_datetime(["2024-05-02"]), "available_ts": [TS("2024-05-02 20:30", tz="UTC")], "accession": "e1"})
    ann = pd.DataFrame({"ticker": "AAA", "end": pd.to_datetime(["2023-09-30", "2022-09-30", "2021-09-30"]), "fy": [2023, 2022, 2021]})
    c, cnt = build_consensus(yahoo, fund, fl, "2026-11-03", ann)
    assert cnt["dropped_missing_estimate_or_reported"] == 1
    assert cnt["duplicate_quarters_dropped"] == 1
    assert c["announce_source"].tolist() == ["sec_8k", "yahoo_eod"]
    assert c["announce_ts"].tolist() == [TS("2024-05-02 20:30", tz="UTC"), TS("2024-08-02 03:59", tz="UTC")]
    assert c["period_end"].tolist() == [TS("2024-03-30"), TS("2024-06-29")]
    assert c["surprise_raw"].round(4).tolist() == [0.13, 0.1]
    assert c["align_days"].tolist() == [33, 33]


def test_fy_fp_from_fiscal_year_end_month():
    ann = pd.DataFrame({"ticker": "AAA", "end": pd.to_datetime(["2023-09-30", "2022-10-01"]), "fy": [2023, 2022]})
    ends = pd.DataFrame({"ticker": "AAA", "end": pd.to_datetime(["2024-03-30", "2024-09-28", "2023-12-30"])})
    fy, fp = fy_fp(ends, ann)
    assert fy.tolist() == [2024, 2024, 2024]
    assert fp.tolist() == ["Q2", "Q4", "Q1"]


def test_drop_excluded_removes_listed_tickers():
    df = pd.DataFrame({"ticker": ["A", "GOOG", "B", "GOOG"], "x": [1, 2, 3, 4]})
    assert drop_excluded(df, ["GOOG", "ZZZ"])["x"].tolist() == [1, 3]
    assert drop_excluded(df, [])["x"].tolist() == [1, 2, 3, 4]
