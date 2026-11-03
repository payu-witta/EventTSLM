import hashlib

import numpy as np
import pandas as pd
import pytest

from pipeline.data import sessions
from pipeline.events import cal
from surprise import harness as h

TICKERS = ["AAA", "BBB", "CCC"]
NQ = 16
PE = pd.date_range("2015-03-31", periods=NQ, freq="QE")
SPLIT = pd.Timestamp("2016-06-15")
ITEM_VALUES = {"eps_diluted": 1.0, "net_income": 100.0, "revenue": 1000.0, "operating_income": 150.0, "gross_profit": 400.0, "assets": 2000.0, "equity": 500.0, "shares_out": 1000.0, "shares_diluted": 1000.0, "dps": 0.25, "debt": 300.0}


def ny(date, hm="07:30"):
    return pd.Timestamp(f"{date:%Y-%m-%d} {hm}", tz="America/New_York").tz_convert("UTC").as_unit("ns")


def toy(split=False):
    grid = sessions("2014-01-01", "2019-06-30")
    cons, fund, raw = [], [], []
    closes = {}
    for k, t in enumerate(TICKERS):
        s = np.random.default_rng(k).normal(0, 0.1, NQ)
        for j, pe in enumerate(PE):
            ad = (pe + pd.Timedelta(days=30) + pd.offsets.BDay(0)).normalize()
            cons.append(dict(ticker=t, announce_date=ad, announce_ts=ny(ad), announce_source="sec_8k", eps_actual=1.0 + 0.05 * j + s[j], eps_consensus=1.0 + 0.05 * j, surprise_raw=s[j], period_end=pe, fy=pe.year, fp=f"Q{pe.quarter}", align_days=(ad - pe).days))
            post = split and t == "AAA" and ad > SPLIT
            for item, v in ITEM_VALUES.items():
                v = v * 2 if post and item in ("shares_out", "shares_diluted") else v / 2 if post and item == "dps" else v
                fund.append(dict(ticker=t, period_end=pe, item=item, value=v, filed=ad, accn=f"{t}-{j}", form="10-Q", derived=False, available_ts=ny(ad), avail_rule="filing"))
        c = 100 + 0.05 * np.arange(len(grid)) + 10 * k
        f = 0.5 if split and t == "AAA" else 1.0
        closes[t] = c * f
        sp = np.where(grid == SPLIT, 2.0, 0.0) if f == 0.5 else np.zeros(len(grid))
        first = grid.to_series().groupby([grid.year, grid.month]).transform("min") == grid
        div = np.where(first & grid.month.isin([1, 4, 7, 10]), 0.25 * f, 0.0)
        raw.append(pd.DataFrame(dict(date=grid, ticker=t, open=c * f, high=c * f, low=c * f, close=c * f, adj_close=c * f, volume=1e6 / f, dividends=div, splits=sp)))
    cons = pd.DataFrame(cons)
    fund = pd.DataFrame(fund)
    for df, cols in ((cons, ["announce_ts"]), (fund, ["available_ts"])):
        for c in cols:
            df[c] = pd.DatetimeIndex(df[c]).as_unit("ns")
    filings = pd.DataFrame(columns=["ticker", "cik", "form", "accession", "filing_date", "report_date", "items", "accepted_ts", "available_ts", "accept_rule"])
    return dict(consensus=cons, fundamentals=fund, filings=filings, prices=pd.concat(raw, ignore_index=True), closes=pd.DataFrame(closes, index=grid))


def cons_row(tables, t, j):
    c = tables["consensus"]
    return c.index[(c["ticker"] == t) & (c["period_end"] == PE[j])][0]


def pick(meta, t, j):
    return np.flatnonzero(((meta["ticker"] == t) & (meta["period_end"] == PE[j])).to_numpy())[0]


def test_alignment_uses_only_announced_quarters():
    tb = toy()
    tb["consensus"].loc[cons_row(tb, "AAA", 9), "surprise_raw"] = 100.0
    blocks, meta = h.build_examples(tb, "paper")
    s = tb["consensus"].query("ticker == 'AAA'").sort_values("period_end")["surprise_raw"].to_numpy()
    i = pick(meta, "AAA", 10)
    sd = s[:9].std()
    np.testing.assert_allclose(blocks["ar"][i], np.clip(s[1:9] / sd, -5, 5), rtol=1e-6)
    assert meta["n_known"][i] == 9
    assert meta["sd_hist"][i] == pytest.approx(sd)
    assert blocks["y_sue"][i] == pytest.approx(np.clip(s[10] / sd, -5, 5))
    assert blocks["y_raw"][i] == pytest.approx(s[10])
    assert meta["close_origin"][i] == pytest.approx(tb["closes"].loc[meta["origin"][i], "AAA"])
    assert blocks["y_pct"][i] == pytest.approx(np.clip(100 * s[10] / meta["close_origin"][i], -2, 2))
    assert meta["mean_known"][i] == pytest.approx(np.clip(s[:9] / sd, -5, 5).mean())
    first = pick(meta, "AAA", 9)
    assert blocks["y_sue"][first] == 5.0
    assert blocks["y_raw"][first] == 100.0


def test_paper_origin_is_fifth_session_after_prior_period_end():
    blocks, meta = h.build_examples(toy(), "paper")
    i = pick(meta, "AAA", 10)
    want = sessions(PE[9] + pd.Timedelta(days=1), PE[9] + pd.Timedelta(days=20))[4]
    assert meta["origin"][i] == want
    assert meta["origin_ts"][i] == cal.closes[want]
    assert meta["announce_ts"][i] > meta["origin_ts"][i]
    assert meta["qblock"][i] == "2017Q3"
    assert meta["year"][i] == 2017
    assert blocks["fin_names"] == h.FIN_NAMES
    assert blocks["fin"].shape == (len(meta), 8, len(h.FIN_NAMES))
    assert blocks["ar"].dtype == np.float32 and blocks["y_sue"].dtype == np.float64


def test_exclusion_counts():
    tb = toy()
    _, meta = h.build_examples(tb, "paper")
    assert meta.attrs["exclusions"] == {"kept": 21, "reasons": {"no_period_end": 0, "no_prev_quarter": 3, "lt8_known": 24}}
    tb["consensus"].loc[cons_row(tb, "CCC", 12), "eps_consensus"] = 0.05
    tb["consensus"].loc[tb["consensus"]["ticker"] == "AAA", "surprise_raw"] = 0.001
    _, meta = h.build_examples(tb, "paper")
    r = meta.attrs["exclusions"]["reasons"]
    assert r["consensus_small"] == 1
    assert "sd_hist_small" not in r
    assert meta.attrs["exclusions"]["kept"] == 20
    assert (meta.loc[meta["ticker"] == "AAA", "sd_hist"] == 0.02).all()


def test_prev_gap_and_missing_period_end_are_excluded():
    tb = toy()
    f = tb["fundamentals"]
    tb["fundamentals"] = f[~((f["ticker"] == "BBB") & (f["period_end"] == PE[11]))]
    tb["consensus"].loc[cons_row(tb, "CCC", 3), "period_end"] = pd.NaT
    _, meta = h.build_examples(tb, "paper")
    r = meta.attrs["exclusions"]["reasons"]
    assert r["no_period_end"] == 1
    assert r["prev_gap"] == 1
    assert not ((meta["ticker"] == "BBB") & (meta["period_end"] == PE[12])).any()


@pytest.mark.parametrize("dt,known", [(-1, 9), (0, 9), (1, 8)])
def test_announcement_availability_at_origin_close(dt, known):
    tb = toy()
    _, base = h.build_examples(tb, "paper")
    o = base["origin_ts"][pick(base, "AAA", 10)]
    tb["consensus"].loc[cons_row(tb, "AAA", 8), "announce_ts"] = (o + pd.Timedelta(minutes=dt)).as_unit("ns")
    _, meta = h.build_examples(tb, "paper")
    i = pick(meta, "AAA", 10)
    assert meta["n_known"][i] == known
    assert meta["lag_announce_ts"][i] <= meta["origin_ts"][i]


@pytest.mark.parametrize("dt,visible", [(-1, True), (0, True), (1, False)])
def test_fundamentals_availability_at_origin_close(dt, visible):
    tb = toy()
    _, base = h.build_examples(tb, "paper")
    o = base["origin_ts"][pick(base, "AAA", 10)]
    f = tb["fundamentals"]
    m = (f["ticker"] == "AAA") & (f["period_end"] == PE[8]) & (f["item"] == "equity")
    tb["fundamentals"].loc[m, "available_ts"] = (o + pd.Timedelta(minutes=dt)).as_unit("ns")
    blocks, meta = h.build_examples(tb, "paper")
    i = pick(meta, "AAA", 10)
    bp = blocks["fin"][i, 7, h.FIN_NAMES.index("bp")]
    assert np.isfinite(blocks["fin"][i, 7, h.FIN_NAMES.index("size")])
    assert np.isfinite(bp) == visible
    if visible:
        px = tb["closes"].loc[sessions(PE[8] + pd.Timedelta(days=1), PE[8] + pd.Timedelta(days=20))[4], "AAA"]
        assert bp == pytest.approx(500 / (px * 1000), rel=1e-5)
    assert meta["lag_fin_ts"][i] <= meta["origin_ts"][i]
    if visible:
        assert meta["lag_fin_ts"][i] == o + pd.Timedelta(minutes=dt)


@pytest.mark.parametrize("hm,day", [("07:30", "2017-07-26"), ("16:00", "2017-07-26"), ("17:30", "2017-07-27")])
def test_post_release_origin_follows_previous_announcement(hm, day):
    tb = toy()
    tb["consensus"].loc[cons_row(tb, "AAA", 9), "announce_ts"] = ny(pd.Timestamp("2017-07-26"), hm)
    _, meta = h.build_examples(tb, "post_release")
    i = pick(meta, "AAA", 10)
    assert meta["origin"][i] == pd.Timestamp(day)
    assert meta["n_known"][i] == 10
    assert meta["lag_announce_ts"][i] <= meta["origin_ts"][i]


def test_planted_leak_raises():
    tb = toy()
    tb["consensus"].loc[cons_row(tb, "AAA", 10), "announce_ts"] = ny(pd.Timestamp("2017-07-06"))
    with pytest.raises(ValueError, match="own origin"):
        h.build_examples(tb, "paper")


def test_assert_causal_flags_tampered_meta():
    _, meta = h.build_examples(toy(), "paper")
    h.assert_causal(meta)
    for c in ("lag_announce_ts", "lag_fin_ts"):
        bad = meta.copy()
        bad.loc[0, c] = bad.loc[0, "origin_ts"] + pd.Timedelta(minutes=1)
        with pytest.raises(ValueError):
            h.assert_causal(bad)
    bad = meta.copy()
    bad.loc[0, "announce_ts"] = bad.loc[0, "origin_ts"]
    with pytest.raises(ValueError):
        h.assert_causal(bad)


def test_split_adjustment_keeps_fin_features():
    a, _ = h.build_examples(toy(), "paper")
    b, _ = h.build_examples(toy(split=True), "paper")
    np.testing.assert_allclose(a["fin"], b["fin"], rtol=1e-4, equal_nan=True)
    assert np.isfinite(a["fin"][:, 7, h.FIN_NAMES.index("dy")]).all()


def test_fin_block_features_hand_values():
    tb = toy()
    blocks, meta = h.build_examples(tb, "paper")
    i = pick(meta, "AAA", 12)
    f = dict(zip(h.FIN_NAMES, blocks["fin"][i, 7]))
    px = tb["closes"].loc[sessions(PE[10] + pd.Timedelta(days=1), PE[10] + pd.Timedelta(days=20))[4], "AAA"]
    assert f["ep"] == pytest.approx(400 / (px * 1000), rel=1e-5)
    assert f["sp"] == pytest.approx(4000 / (px * 1000), rel=1e-5)
    assert f["sales_g"] == pytest.approx(0.0, abs=1e-6)
    assert f["oi_assets"] == pytest.approx(600 / 2000, rel=1e-5)
    assert f["roe"] == pytest.approx(0.8, rel=1e-5)
    assert f["lev"] == pytest.approx(300 / (300 + px * 1000), rel=1e-5)
    assert f["dy"] == pytest.approx(1.0 / px, rel=1e-5)
    assert f["size"] == pytest.approx(np.log(px * 1000), rel=1e-5)
    assert meta["n_fin_quarters"][i] == 8
    j = pick(meta, "AAA", 9)
    ep, bp = h.FIN_NAMES.index("ep"), h.FIN_NAMES.index("bp")
    assert meta["n_fin_quarters"][j] == 8
    assert np.isnan(blocks["fin"][j, :3, ep]).all() and np.isfinite(blocks["fin"][j, 3:, ep]).all()
    assert np.isfinite(blocks["fin"][j, :, bp]).all()


def test_save_load_roundtrip(tmp_path):
    blocks, meta = h.build_examples(toy(), "paper")
    h.save_examples(blocks, meta, tmp_path / "out")
    b2, m2 = h.load_examples(tmp_path / "out")
    for k in ("ar", "fin", "y_sue", "y_pct", "y_raw"):
        np.testing.assert_array_equal(blocks[k], b2[k])
    assert b2["fin_names"] == h.FIN_NAMES
    pd.testing.assert_frame_equal(meta, m2, check_dtype=False)
    assert m2.attrs["exclusions"] == meta.attrs["exclusions"]


def mk_meta(pes, ann_days=37):
    pe = pd.DatetimeIndex(pes).as_unit("ns")
    o = (pe + pd.Timedelta(days=7)).tz_localize("UTC")
    return pd.DataFrame(dict(ticker="AAA", period_end=pe, origin_ts=o, announce_ts=o + pd.Timedelta(days=ann_days - 7)))


def test_paper_split_purges_train_rows_announced_after_val_origin():
    meta = mk_meta(pd.date_range("2009-03-31", "2022-12-31", freq="QE"))
    late = meta.index[meta["period_end"] == "2015-12-31"][0]
    meta.loc[late, "announce_ts"] = pd.Timestamp("2016-05-01", tz="UTC")
    sp = h.paper_split(meta)
    assert late not in sp["train"]
    assert meta.index[meta["period_end"] == "2015-09-30"][0] in sp["train"]
    assert meta.loc[sp["train"], "period_end"].between("2010-01-01", "2015-12-31").all()
    assert (meta.loc[sp["val"], "period_end"].dt.year == 2016).all()
    assert meta.loc[sp["test"], "period_end"].between("2017-01-01", "2020-12-31").all()
    assert all(meta.loc[v, "period_end"].max() < pd.Timestamp("2021-01-01") for v in sp.values())


def test_paper_split_purges_val_rows_announced_after_test_origin():
    meta = mk_meta(pd.date_range("2009-03-31", "2022-12-31", freq="QE"))
    late = meta.index[meta["period_end"] == "2016-12-31"][0]
    meta.loc[late, "announce_ts"] = pd.Timestamp("2017-05-01", tz="UTC")
    assert late not in h.paper_split(meta)["val"]


def test_chrono_folds_purge_and_cap():
    meta = mk_meta(pd.date_range("2009-03-31", "2023-12-31", freq="QE"))
    late = meta.index[meta["period_end"] == "2016-12-31"][0]
    meta.loc[late, "announce_ts"] = pd.Timestamp("2017-05-01", tz="UTC")
    folds = h.chrono_folds(meta)
    assert [y for _, _, y in folds] == [str(p) for p in pd.period_range("2016Q1", "2021Q4", freq="Q")]
    for tr, va, y in folds:
        assert (meta.loc[va, "period_end"].dt.to_period("Q").astype(str) == y).all()
        assert (meta.loc[tr, "period_end"] < pd.Period(y).start_time).all()
        assert (meta.loc[tr, "announce_ts"] <= meta.loc[va, "origin_ts"].min()).all()
    assert late not in folds[4][0]
    assert late in folds[3][1]
    assert max(meta.loc[np.r_[tuple(np.r_[tr, va] for tr, va, _ in folds)], "period_end"]) < pd.Timestamp("2022-01-01")


def test_chrono_test_is_locked_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "ROOT", tmp_path)
    meta = mk_meta(pd.date_range("2020-03-31", "2026-12-31", freq="QE"))
    with pytest.raises(PermissionError):
        h.chrono_test(meta, None)
    with pytest.raises(PermissionError):
        h.chrono_test(meta, hashlib.sha256(b"open").hexdigest())
    log = (tmp_path / "DONOTCOMMIT" / "test_access.log").read_text().splitlines()
    assert len(log) == 2 and all(r.endswith("\trefused") for r in log)
    assert "test_surprise.py" in log[0]
    (tmp_path / "runs" / "surprise").mkdir(parents=True)
    (tmp_path / "runs" / "surprise" / "UNLOCK").write_text("open\n")
    with pytest.raises(PermissionError):
        h.chrono_test(meta, "wrong")
    idx = h.chrono_test(meta, hashlib.sha256(b"open").hexdigest())
    assert meta.loc[idx, "period_end"].between("2022-01-01", "2026-06-30").all()
    assert len(idx) == 18
    log = (tmp_path / "DONOTCOMMIT" / "test_access.log").read_text().splitlines()
    assert [r.split("\t")[2] for r in log] == ["refused", "refused", "refused", "granted"]


def test_metrics_by_hand():
    y = np.array([1.0, -2.0, 3.0])
    p = np.array([0.0, 0.0, 1.0])
    m = h.metrics(y, p)
    assert m["mse"] == pytest.approx((1 + 4 + 4) / 3)
    assert m["mae"] == pytest.approx((1 + 2 + 2) / 3)
    assert h.r2(m["mse"], np.mean(y**2)) == pytest.approx(1 - 3 / (14 / 3))
    assert h.by_year([2016, 2016, 2017], [1.0, 3.0, 5.0]) == {2016: {"mean": 2.0, "n": 2}, 2017: {"mean": 5.0, "n": 1}}


def test_bootstrap_intervals():
    rng = np.random.default_rng(1)
    d = rng.normal(0.1, 1.0, 400)
    q = np.repeat([f"{2010 + i // 4}Q{i % 4 + 1}" for i in range(40)], 10)
    t = np.tile([f"T{i}" for i in range(20)], 20)
    for r in (h.block_bootstrap(d, q), h.cluster_bootstrap(d, t)):
        assert set(r) == {"mean", "lo", "hi"}
        assert r["mean"] == pytest.approx(d.mean())
        assert r["lo"] < r["mean"] < r["hi"]
    assert h.block_bootstrap(d, q, n=200, seed=3) == h.block_bootstrap(d, q, n=200, seed=3)
    flat = h.block_bootstrap(np.full(40, 0.5), q[:40])
    assert flat["lo"] == flat["hi"] == 0.5


def test_dm_hac():
    q = np.repeat([f"{2010 + i // 4}Q{i % 4 + 1}" for i in range(40)], 5)
    z = h.dm_hac(np.zeros(200), q)
    assert z["t"] == 0.0 and z["p"] == 1.0 and z["T"] == 40 and z["lag"] == 3
    d = np.random.default_rng(2).normal(0.5, 1.0, 200)
    r = h.dm_hac(d, q)
    assert r["t"] > 2 and r["p"] < 0.05
    assert h.dm_hac(-d, q)["t"] == pytest.approx(-r["t"])


def test_relative_change():
    d = np.random.default_rng(3).normal(-0.1, 0.5, 200)
    q = np.repeat([f"{2010 + i // 4}Q{i % 4 + 1}" for i in range(20)], 10)
    t = np.tile([f"T{i}" for i in range(10)], 20)
    r = h.relative(0.9, 1.0, d, q, t)
    assert r["pct"] == pytest.approx(-10.0)
    assert r["block"]["mean"] == pytest.approx(100 * d.mean())
    assert r["block"]["lo"] < r["block"]["hi"] and r["cluster"]["lo"] < r["cluster"]["hi"]


def hand(n=3):
    ar = np.arange(n * 8, dtype=np.float32).reshape(n, 8) / 10
    meta = pd.DataFrame(dict(mean_known=[0.5, -0.5, 2.0][:n], origin_ts=pd.date_range("2016-01-01", periods=n, tz="UTC")))
    return ar, np.full((n, 8, len(h.FIN_NAMES)), np.nan, dtype=np.float32), meta


def test_simple_baselines_on_three_rows():
    ar, fin, meta = hand()
    y = np.array([1.0, 2.0, 6.0])
    run = {k: h.BASELINES[k](ar, fin, meta, y, 0)(ar, fin, meta) for k in ("zero", "last", "mean_exp", "mean8", "consensus_only")}
    np.testing.assert_array_equal(run["zero"], np.zeros(3))
    np.testing.assert_allclose(run["last"], [0.7, 1.5, 2.3], rtol=1e-6)
    np.testing.assert_allclose(run["mean_exp"], [0.5, -0.5, 2.0])
    np.testing.assert_allclose(run["mean8"], ar.mean(axis=1), rtol=1e-6)
    np.testing.assert_allclose(run["consensus_only"], np.full(3, 3.0))
    assert set(h.BASELINES) == {"zero", "last", "mean_exp", "mean8", "ar_ols", "ridge", "lgbm", "consensus_only"}


def rand_blocks(n=300, seed=0):
    rng = np.random.default_rng(seed)
    ar = rng.normal(size=(n, 8)).astype(np.float32)
    fin = rng.normal(size=(n, 8, len(h.FIN_NAMES))).astype(np.float32)
    fin[rng.random(fin.shape) < 0.1] = np.nan
    meta = pd.DataFrame(dict(mean_known=ar.mean(axis=1), origin_ts=pd.date_range("2010-01-01", periods=n, freq="D", tz="UTC")))
    return ar, fin, meta


def test_ar_ols_recovers_coefficients():
    ar, fin, meta = rand_blocks(80)
    w = np.arange(1, 9) / 10
    y = 0.3 + ar @ w
    pred = h.BASELINES["ar_ols"](ar, fin, meta, y, 0)
    np.testing.assert_allclose(pred(ar, fin, meta), y, atol=1e-5)
    a2 = np.random.default_rng(5).normal(size=(5, 8)).astype(np.float32)
    np.testing.assert_allclose(pred(a2, fin[:5], meta.iloc[:5]), 0.3 + a2 @ w, atol=1e-5)


@pytest.mark.parametrize("name", ["ridge", "lgbm"])
def test_learned_baselines_fit_and_handle_missing(name):
    ar, fin, meta = rand_blocks()
    y = 0.8 * ar[:, -1] + 0.1 * np.random.default_rng(1).normal(size=len(ar))
    pred = h.BASELINES[name](ar[:200], fin[:200], meta.iloc[:200], y[:200], 0)
    p = pred(ar[200:], fin[200:], meta.iloc[200:])
    assert p.shape == (100,) and np.isfinite(p).all()
    assert np.corrcoef(p, y[200:])[0, 1] > 0.8
    clean = fin[:200].copy()
    clean[np.isnan(clean)] = 0.0
    p2 = h.BASELINES[name](ar[:200], clean, meta.iloc[:200], y[:200], 0)(ar[200:], fin[200:], meta.iloc[200:])
    assert np.isfinite(p2).all()


def test_winsor_bounds_and_clip_pred():
    x = np.c_[np.arange(200.0), np.full(200, np.nan)]
    b = h.bounds(x)
    assert b[0][0, 0] == pytest.approx(1.99) and b[1][0, 0] == pytest.approx(197.01)
    assert b[0][0, 1] == -np.inf and b[1][0, 1] == np.inf
    w = h.winsor(np.array([[-5.0, 3.0], [1e6, np.nan]]), b)
    assert w[0, 0] == pytest.approx(1.99) and w[1, 0] == pytest.approx(197.01) and w[0, 1] == 3.0 and np.isnan(w[1, 1])
    np.testing.assert_array_equal(h.clip_pred([-9.0, 0.5, 12.0]), [-5.0, 0.5, 5.0])


@pytest.mark.parametrize("name", ["ridge", "lgbm"])
def test_learned_baselines_ignore_extreme_feature_at_predict(name):
    ar, fin, meta = rand_blocks()
    y = 0.8 * ar[:, -1] + 0.1 * np.random.default_rng(1).normal(size=len(ar))
    pred = h.BASELINES[name](ar[:200], fin[:200], meta.iloc[:200], y[:200], 0)
    big = fin[200:].copy()
    big[0, 7, 0] = 1e6
    p0 = pred(ar[200:], fin[200:], meta.iloc[200:])
    p1 = pred(ar[200:], big, meta.iloc[200:])
    assert abs(p1[0] - p0[0]) < 0.5
    np.testing.assert_allclose(p1[1:], p0[1:])


def test_select_and_score_per_fold_and_pooled():
    ar, fin, meta = rand_blocks(60)
    y = ar[:, -1] * 2
    blocks = dict(ar=ar, fin=fin, y_sue=y.astype(np.float64))
    folds = [(np.arange(0, 20), np.arange(20, 30), 2016), (np.arange(0, 30), np.arange(30, 45), 2017)]
    per, pooled = h.select_and_score(h.BASELINES["last"], blocks, meta, folds)
    assert set(per) == {2016, 2017}
    assert per[2016]["mse"] == pytest.approx(np.mean((y[20:30] - ar[20:30, -1]) ** 2))
    assert per[2016]["mse_zero"] == pytest.approx(np.mean(y[20:30] ** 2))
    assert per[2016]["mse_mean"] == pytest.approx(np.mean((y[20:30] - y[:20].mean()) ** 2))
    assert per[2017]["r2_zero"] == pytest.approx(1 - per[2017]["mse"] / per[2017]["mse_zero"])
    assert pooled["n"] == 25
    np.testing.assert_array_equal(pooled["idx"], np.arange(20, 45))
    assert pooled["mse"] == pytest.approx(np.mean((y[20:45] - ar[20:45, -1]) ** 2))
