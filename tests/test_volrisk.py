import importlib
import inspect
import sys
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from pipeline.data import sessions
from volrisk import harness as h

TICKERS = ["ZZZ", "AAA", "MMM"]


def sim_close(idx, tickers, seed=0):
    rng = np.random.default_rng(seed)
    n = len(idx)
    out = {}
    for t in tickers:
        r = np.zeros(n)
        s2 = 1.2
        for i in range(1, n):
            s2 = 0.05 + 0.08 * r[i - 1] ** 2 + 0.88 * s2
            r[i] = np.sqrt(s2) * rng.standard_t(6) / np.sqrt(1.5)
        out[t] = 100 * np.exp(np.cumsum(r) / 100)
    return pd.DataFrame(out, index=idx)


def toy_long(close, adj=None, seed=1):
    rng = np.random.default_rng(seed)
    adj = np.ones(len(close)) if adj is None else np.asarray(adj)
    parts = []
    for t in close.columns:
        c = close[t].to_numpy()
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.002, len(c)))
        hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.005, len(c))))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.005, len(c))))
        parts.append(pd.DataFrame({"date": close.index.astype("datetime64[ms]"), "ticker": t, "open": o, "high": hi, "low": lo, "close": c, "adj_close": c * adj, "volume": rng.uniform(1e6, 2e6, len(c)), "dividends": 0.0, "splits": 0.0}))
    return pd.concat(parts, ignore_index=True)


def toy_wide(tmp_path, close, adj=None):
    path = tmp_path / "raw.parquet"
    toy_long(close, adj).to_parquet(path)
    return h.load_wide(str(path))


@pytest.fixture
def close():
    return sim_close(sessions("2020-06-01", "2022-03-31"), TICKERS)


@pytest.fixture
def wide(tmp_path, close):
    return toy_wide(tmp_path, close)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    idx = sessions("2015-01-02", "2018-12-31")
    w = toy_wide(tmp_path_factory.mktemp("big"), sim_close(idx, ["AAA", "BBB"]))
    panel = h.build_panel(w)
    return w, panel


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    idx = sessions("2015-01-02", "2021-12-31")
    w = toy_wide(tmp_path_factory.mktemp("full"), sim_close(idx, ["AAA", "BBB"], seed=3))
    return w, h.build_panel(w)


def test_load_wide_shape_and_adjusted_keys(wide, close):
    assert sorted(wide) == sorted(["open", "high", "low", "close", "adj_close", "volume", "aopen", "ahigh", "alow", "aclose"])
    for w in wide.values():
        assert list(w.columns) == ["AAA", "MMM", "ZZZ"]
        assert w.dtypes.eq("float64").all()
        assert w.index.equals(sessions("2020-06-01", "2022-03-31"))
    np.testing.assert_allclose(wide["aclose"].to_numpy(), close[["AAA", "MMM", "ZZZ"]].to_numpy())


def test_load_wide_raises_on_missing_cell(tmp_path, close):
    long = toy_long(close)
    long = long.drop(long.index[40])
    path = tmp_path / "raw.parquet"
    long.to_parquet(path)
    with pytest.raises(ValueError):
        h.load_wide(str(path))


def test_load_external_ffill_limit_and_missing_folder(tmp_path):
    idx = sessions("2020-06-01", "2020-09-30")
    for name, cols in [("vix", ["open", "high", "low", "close"]), ("gspc", ["open", "high", "low", "close", "volume"])]:
        keep = idx.delete(list(range(10, 14)) + list(range(20, 23)))
        df = pd.DataFrame({c: np.arange(len(keep), dtype=float) for c in cols}, index=keep)
        df.index.name = "date"
        df.reset_index().assign(date=lambda d: d["date"].astype("datetime64[ms]")).to_parquet(tmp_path / f"{name}.parquet")
    ext = h.load_external(str(tmp_path), idx)
    assert list(ext.columns) == ["vix_open", "vix_high", "vix_low", "vix_close", "spx_open", "spx_high", "spx_low", "spx_close"]
    assert ext.index.equals(idx)
    assert ext["vix_close"].iloc[10:13].notna().all()
    assert np.isnan(ext["vix_close"].iloc[13])
    assert ext["spx_close"].iloc[20:23].notna().all()
    assert h.load_external(str(tmp_path / "nope")) is None


def test_target_alignment(wide):
    panel = h.build_panel(wide)
    idx = wide["aclose"].index
    n = len(idx)
    r = np.log(wide["aclose"] / wide["aclose"].shift(1))
    assert panel.index.names == ["date", "ticker"]
    assert panel.index.is_monotonic_increasing
    assert panel["pos"].min() == h.WARMUP and panel["pos"].max() == n - 6
    assert panel.index.get_level_values("date").max() == idx[n - 6]
    for t in ["AAA", "MMM", "ZZZ"]:
        r2 = r[t].to_numpy() ** 2
        s = r2[1]
        ew = {1: s}
        for i in range(2, n):
            s = h.LAMBDA * s + (1 - h.LAMBDA) * r2[i]
            ew[i] = s
        for p in [h.WARMUP, 300, 400, n - 6]:
            row = panel.loc[(idx[p], t)]
            np.testing.assert_allclose(row["rv_fwd"], r2[p + 1 : p + 6].sum())
            np.testing.assert_allclose(row["rv5"], r2[p - 4 : p + 1].sum())
            np.testing.assert_allclose(row["rv22_5"], 5 / 22 * r2[p - 21 : p + 1].sum())
            np.testing.assert_allclose(row["ewma5"], 5 * ew[p])
            np.testing.assert_allclose(row["y"], np.log(r2[p + 1 : p + 6].sum() + h.EPS))
            np.testing.assert_allclose(row["lrv1"], np.log(5 * r2[p] + h.EPS))
            np.testing.assert_allclose(row["lrv5"], np.log(r2[p - 4 : p + 1].sum() + h.EPS))
            np.testing.assert_allclose(row["lrv22"], np.log(5 / 22 * r2[p - 21 : p + 1].sum() + h.EPS))
            assert row["tend"] == idx[p + 5]
            assert row["pos"] == p
    assert not panel.isna().any().any()


def test_no_lookahead(tmp_path, close):
    p = 330
    base = h.build_panel(toy_wide(tmp_path, close))
    feats = [c for c in base.columns if c not in ("rv_fwd", "y")]
    after = close.copy()
    after.iloc[p + 1 :] *= 1.1
    pert = h.build_panel(toy_wide(tmp_path, after))
    d = close.index[p]
    for t in TICKERS:
        assert pert.loc[(d, t), feats].equals(base.loc[(d, t), feats])
        assert pert.loc[(d, t), "rv_fwd"] != base.loc[(d, t), "rv_fwd"]
        assert pert.loc[(d, t), "y"] != base.loc[(d, t), "y"]
    early = base.index.get_level_values("date") <= d
    assert pert.loc[early, feats].equals(base.loc[early, feats])
    at = close.copy()
    at.iloc[p:] *= 1.1
    pert = h.build_panel(toy_wide(tmp_path, at))
    for t in TICKERS:
        np.testing.assert_allclose(pert.loc[(d, t), "rv_fwd"], base.loc[(d, t), "rv_fwd"])
        assert pert.loc[(d, t), "r"] != base.loc[(d, t), "r"]


def test_adjusted_prices(tmp_path, close):
    k = 320
    adj = np.where(np.arange(len(close)) < k, 0.98, 1.0)
    w = toy_wide(tmp_path, close, adj)
    r = np.log(w["aclose"] / w["aclose"].shift(1))
    raw = np.log(w["close"] / w["close"].shift(1))
    other = np.ones(len(close), dtype=bool)
    other[[0, k]] = False
    np.testing.assert_allclose(r.to_numpy()[other], raw.to_numpy()[other], atol=1e-12)
    np.testing.assert_allclose(r.iloc[k].to_numpy(), raw.iloc[k].to_numpy() + np.log(1 / 0.98))
    np.testing.assert_allclose(np.log(w["ahigh"] / w["alow"]).to_numpy(), np.log(w["high"] / w["low"]).to_numpy())
    pk = (np.log(w["ahigh"] / w["alow"]) ** 2 / (4 * np.log(2))).to_numpy()
    np.testing.assert_allclose(pk, (np.log(w["high"] / w["low"]) ** 2 / (4 * np.log(2))).to_numpy())
    gap = np.log(w["aopen"] / w["aclose"].shift(1))
    raw_gap = np.log(w["open"] / w["close"].shift(1))
    np.testing.assert_allclose(gap.to_numpy()[other], raw_gap.to_numpy()[other], atol=1e-12)
    f = w["adj_close"] / w["close"]
    exp = np.log(w["open"].iloc[k] * f.iloc[k] / (w["close"].iloc[k - 1] * f.iloc[k - 1]))
    np.testing.assert_allclose(gap.iloc[k].to_numpy(), exp.to_numpy())


def test_folds(full):
    w, panel = full
    dev = h.dev_panel(panel)
    fs = h.folds(dev)
    assert [y for y, _, _ in fs] == h.FOLD_YEARS
    dates = dev.index.get_level_values("date")
    idx = w["aclose"].index
    prev = None
    for y, tr, va in fs:
        first = idx[idx.searchsorted(pd.Timestamp(year=y, month=1, day=1))]
        assert tr.any() and va.any()
        assert (dev["tend"][tr] < first).all()
        assert (dates[va].year == y).all()
        assert dev["pos"][tr].max() == idx.get_loc(first) - 6
        assert not (tr & va).any()
        if prev is not None:
            assert tr.sum() > prev.sum()
            assert not (prev & ~tr).any()
        prev = tr


def test_inner_split(full):
    w, panel = full
    dev = h.dev_panel(panel)
    idx = dev.index.get_level_values("date").unique().sort_values()
    for y, tr, va in h.folds(dev, [2019, 2021]):
        d = dev.index.get_level_values("date")[tr]
        fit, tail = h.inner_split(d, idx)
        assert not (fit & tail).any()
        assert len(d[tail].unique()) == 252
        assert d[tail].min() == d.unique().sort_values()[-252]
        assert (dev["tend"][tr][fit] < d[tail].min()).all()
        assert dev["pos"][tr][fit].max() == dev["pos"][tr][tail].min() - 6
        assert fit.sum() + tail.sum() < tr.sum()


def test_dev_filter_and_confirmation(wide, monkeypatch):
    panel = h.build_panel(wide)
    dev = h.dev_panel(panel)
    cut = pd.Timestamp(h.DEV_END)
    assert panel["tend"].max() >= cut
    assert (dev["tend"] < cut).all()
    assert len(dev) == (panel["tend"] < cut).sum() < len(panel)
    assert dev.index.get_level_values("date").max() == wide["aclose"].index[wide["aclose"].index.searchsorted(cut) - 6]
    monkeypatch.delenv("VOLRISK_CONFIRMATION", raising=False)
    with pytest.raises(RuntimeError, match="confirmation reads are locked"):
        h.confirmation_panel(panel)
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "0")
    with pytest.raises(RuntimeError, match="confirmation reads are locked"):
        h.confirmation_panel(panel)
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "1")
    conf = h.confirmation_panel(panel)
    assert (conf.index.get_level_values("date") >= cut).all()
    assert conf.index.get_level_values("date").min() == wide["aclose"].index[wide["aclose"].index.searchsorted(cut)]
    assert len(conf) + len(dev) == len(panel) - 5 * len(TICKERS)
    assert dev.index.intersection(conf.index).empty
    gap = panel.index.difference(dev.index.append(conf.index))
    assert (panel.loc[gap, "tend"] >= cut).all() and (gap.get_level_values("date") < cut).all()


def test_load_holdout_guard(tmp_path, close, monkeypatch):
    path = tmp_path / "raw.parquet"
    toy_long(close).to_parquet(path)
    monkeypatch.delenv("VOLRISK_CONFIRMATION", raising=False)
    assert not h.confirmation_enabled()
    with pytest.raises(RuntimeError, match="holdout reads are locked"):
        h.load_holdout(str(path))
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "0")
    assert not h.confirmation_enabled()
    with pytest.raises(RuntimeError, match="holdout reads are locked"):
        h.load_holdout(str(path))
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "1")
    assert h.confirmation_enabled()
    out = h.load_holdout(str(path))
    assert sorted(out) == sorted(h.load_wide(str(path)))
    assert list(out["aclose"].columns) == ["AAA", "MMM", "ZZZ"]


def test_horizon_env_rescales_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLRISK_H", "22")
    importlib.reload(h)
    try:
        idx = sessions("2015-01-02", "2021-12-31")
        w = toy_wide(tmp_path, sim_close(idx, ["AAA", "BBB"], seed=3))
        panel = h.build_panel(w)
        n = len(idx)
        assert h.H == 22 and h.HSUF == "_h22"
        assert h.EPS == pytest.approx(4.4e-6)
        r = np.log(w["aclose"] / w["aclose"].shift(1))
        for t in ["AAA", "BBB"]:
            r2 = r[t].to_numpy() ** 2
            s = r2[1]
            ew = {1: s}
            for i in range(2, n):
                s = h.LAMBDA * s + (1 - h.LAMBDA) * r2[i]
                ew[i] = s
            for p in [h.WARMUP, 600, 1200, n - 23]:
                row = panel.loc[(idx[p], t)]
                np.testing.assert_allclose(row["rv_fwd"], r2[p + 1 : p + 23].sum())
                np.testing.assert_allclose(row["y"], np.log(r2[p + 1 : p + 23].sum() + 4.4e-6))
                np.testing.assert_allclose(row["rv5"], 22 / 5 * r2[p - 4 : p + 1].sum())
                np.testing.assert_allclose(row["rv22_5"], r2[p - 21 : p + 1].sum())
                np.testing.assert_allclose(row["ewma5"], 22 * ew[p])
                np.testing.assert_allclose(row["lrv1"], np.log(22 * r2[p] + 4.4e-6))
                np.testing.assert_allclose(row["lrv5"], np.log(22 / 5 * r2[p - 4 : p + 1].sum() + 4.4e-6))
                np.testing.assert_allclose(row["lrv22"], np.log(r2[p - 21 : p + 1].sum() + 4.4e-6))
                assert row["tend"] == idx[p + 22]
        assert panel["pos"].max() == n - 23
        dev = h.dev_panel(panel)
        assert (dev["tend"] < pd.Timestamp(h.DEV_END)).all()
        dates = dev.index.get_level_values("date").unique().sort_values()
        for y, tr, va in h.folds(dev, [2019, 2021]):
            first = idx.get_loc(idx[idx.searchsorted(pd.Timestamp(year=y, month=1, day=1))])
            assert dev["pos"][tr].max() == first - 23
            d = dev.index.get_level_values("date")[tr]
            fit, tail = h.inner_split(d, dates)
            assert len(d[tail].unique()) == 252
            assert dev["pos"][tr][fit].max() == dev["pos"][tr][tail].min() - 23
        assert inspect.signature(h.block_bootstrap).parameters["block"].default == 44
        assert inspect.signature(h.dm_test).parameters["lags"].default == 22
    finally:
        monkeypatch.delenv("VOLRISK_H")
        importlib.reload(h)
    assert h.H == 5 and h.HSUF == "" and h.EPS == 1e-6


def test_folds_raise_on_empty(wide):
    panel = h.build_panel(wide)
    with pytest.raises(ValueError):
        h.folds(panel, [2020])
    with pytest.raises(ValueError):
        h.folds(panel, [2030])


def test_metric_values():
    f = np.array([1e-3, 4e-4, 2e-3])
    assert h.qlike(f - h.EPS, f) == pytest.approx(0, abs=1e-12)
    assert h.qlike(2 * f - h.EPS, f) == pytest.approx(1 - np.log(2))
    np.testing.assert_allclose(h.qlike_rows(2 * f - h.EPS, f), np.full(3, 1 - np.log(2)))
    a = np.array([0.5, -1.0, 2.0])
    b = np.array([0.0, 0.5, 1.0])
    assert h.log_mse(np.exp(a) - h.EPS, np.exp(b)) == pytest.approx(np.mean((a - b) ** 2))
    assert h.sqrt_mae(np.array([4.0, 9.0]), np.array([1.0, 16.0])) == pytest.approx(1.0)
    d = np.repeat(pd.to_datetime(["2020-01-02", "2020-01-03"]), 3)
    rv = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    f = np.array([10.0, 20.0, 30.0, 30.0, 20.0, 10.0])
    assert h.date_spearman(d, rv, f) == pytest.approx(0.0)
    assert h.date_spearman(d[:3], rv[:3], f[:3]) == pytest.approx(1.0)
    assert h.date_spearman(d[3:], rv[3:], f[3:]) == pytest.approx(-1.0)


def test_date_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    d = np.repeat(pd.date_range("2020-01-01", periods=30), 8)
    rv = rng.lognormal(size=len(d))
    f = rv * rng.lognormal(0, 0.8, len(d))
    exp = np.mean([spearmanr(rv[i : i + 8], f[i : i + 8])[0] for i in range(0, len(d), 8)])
    assert h.date_spearman(d, rv, f) == pytest.approx(exp)


def test_daily_mean():
    d = pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-03", "2020-01-02"])
    s = h.daily_mean(d, np.array([1.0, 2.0, 3.0, 4.0]))
    assert s.index.name == "date"
    assert list(s.index) == list(pd.to_datetime(["2020-01-02", "2020-01-03"]))
    assert list(s.values) == [3.0, 2.0]


def test_calibrate_recovers_lognormal_bias():
    rng = np.random.default_rng(0)
    g = np.exp(rng.normal(-8, 1, 200000))
    s = 0.5
    rv = g * np.exp(s * rng.normal(size=g.size)) - h.EPS
    assert h.calibrate(rv, g) == pytest.approx(np.exp(0.5 * s**2), rel=0.01)


def test_block_bootstrap():
    rng = np.random.default_rng(0)
    d = rng.normal(0.5, 1.0, 500)
    lo, hi = h.block_bootstrap(d)
    assert lo <= d.mean() <= hi
    assert hi - lo < 0.5
    assert h.block_bootstrap(d) == (lo, hi)
    lo, hi = h.block_bootstrap(np.full(25, 0.3))
    assert lo == pytest.approx(0.3) and hi == pytest.approx(0.3)
    lo, hi = h.block_bootstrap(rng.normal(0, 1, 40), block=10, n=200)
    assert lo <= hi


def test_dm_test():
    rng = np.random.default_rng(0)
    t, p = h.dm_test(rng.normal(0, 1, 2000))
    assert abs(t) < 3 and 0 <= p <= 1
    t, p = h.dm_test(rng.normal(0.2, 1, 2000))
    assert t > 5 and p < 1e-6
    d = rng.normal(0.1, 1, 300)
    e = d - d.mean()
    n = len(d)
    s = e @ e / n + 2 * sum((1 - j / 11) * (e[j:] @ e[:-j]) / n for j in range(1, 11))
    t, _ = h.dm_test(d)
    assert t == pytest.approx(d.mean() / np.sqrt(s / n))


def test_compare_keys_and_signs():
    rng = np.random.default_rng(0)
    idx = sessions("2020-01-02", "2020-12-31")
    d = np.repeat(idx, 5)
    f_true = np.exp(rng.normal(-8, 0.5, len(d)))
    rv = f_true * np.exp(rng.normal(0, 0.7, len(d)))
    f_ref = f_true * np.exp(rng.normal(0, 0.6, len(d)))
    out = h.compare(d, rv, f_true, f_ref)
    assert sorted(out) == sorted(["qlike", "qlike_ref", "rel_pct", "log_mse", "spearman", "sqrt_mae", "lo", "hi", "lo_pct", "hi_pct", "dm_t", "dm_p"])
    assert out["rel_pct"] == pytest.approx(100 * (out["qlike"] - out["qlike_ref"]) / out["qlike_ref"])
    assert out["lo_pct"] == pytest.approx(100 * out["lo"] / out["qlike_ref"])
    assert out["hi_pct"] == pytest.approx(100 * out["hi"] / out["qlike_ref"])
    assert out["lo"] <= out["hi"] < 0
    assert out["rel_pct"] < 0 and out["dm_t"] < 0 and out["dm_p"] < 0.05


def test_simple_baselines_follow_panel(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    np.testing.assert_array_equal(h.bl_rv5(panel, va), panel["rv5"].to_numpy()[va])
    np.testing.assert_array_equal(h.bl_rv22(panel, va), panel["rv22_5"].to_numpy()[va])
    np.testing.assert_array_equal(h.bl_ewma(panel, va), panel["ewma5"].to_numpy()[va])


def test_har_baselines(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    for fn in [h.bl_har_ticker, h.bl_har_pooled]:
        f = fn(panel, tr, va)
        assert f.shape == (va.sum(),) and f.dtype == np.float64
        assert np.isfinite(f).all() and (f > 0).all()
        assert 0.2 < np.median(f) / np.median(panel["rv_fwd"].to_numpy()[va]) < 5


def test_har_pooled_ticker_intercepts(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    shifted = panel.copy()
    shifted["y"] = shifted["y"] + np.where(panel.index.get_level_values("ticker") == "BBB", 1.0, 0.0)
    a = h.bl_har_pooled(panel, tr, va)
    b = h.bl_har_pooled(shifted, tr, va)
    bbb = panel.index.get_level_values("ticker")[va] == "BBB"
    ratio = b / a
    np.testing.assert_allclose(ratio[bbb] / ratio[~bbb].mean(), np.e, rtol=1e-6)
    np.testing.assert_allclose(ratio[~bbb], ratio[~bbb][0], rtol=1e-6)


def test_garch_toy_aligned_and_causal(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    f = h.bl_garch(w, panel, tr, va)
    assert f.shape == (va.sum(),)
    assert np.isfinite(f).all() and (f > 0).all()
    assert 0.2 < np.median(f) / np.median(panel["rv_fwd"].to_numpy()[va]) < 5
    idx = w["aclose"].index
    p = idx.get_loc(pd.Timestamp("2018-06-01"))
    w2 = {k: v.copy() for k, v in w.items()}
    w2["aclose"].iloc[p + 1 :] *= 1.5
    f2 = h.bl_garch(w2, panel, tr, va)
    dates = panel.index.get_level_values("date")[va]
    before = np.asarray(dates <= idx[p])
    np.testing.assert_allclose(f2[before], f[before], rtol=1e-9)
    assert not np.allclose(f2[~before], f[~before])


def test_lgb_har_runs(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    f = h.bl_lgb_har(panel, tr, va, rounds=30)
    assert f.shape == (va.sum(),) and np.isfinite(f).all() and (f > 0).all()


def lgb_toy(rv, n_va=100):
    rng = np.random.default_rng(0)
    n = len(rv)
    x = rng.normal(size=(n, 3))
    fit = np.arange(n) < 400
    tail = ~fit
    params = {"objective": "regression", "num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20, "num_threads": 2, "seed": 0, "verbose": -1}
    return x, fit, tail, rng.normal(size=(n_va, 3)), params


def test_lgb_predict_regression_calibrates_on_fit_rows():
    rng = np.random.default_rng(1)
    rv = rng.uniform(0, 2e-3, 600)
    rv[400:] *= 3
    y = np.full(600, np.log(1e-3))
    x, fit, tail, x_va, params = lgb_toy(rv)
    f, it, ft = h.lgb_predict(x, y, rv, fit, tail, x_va, params, 50, 10)
    assert f.shape == (100,) and it >= 1
    np.testing.assert_allclose(f, np.full(100, (rv[fit] + h.EPS).mean()), rtol=1e-6)
    np.testing.assert_allclose(ft, f[0], rtol=1e-6)
    assert ft.shape == (tail.sum(),)
    assert abs(f[0] - (rv[tail] + h.EPS).mean()) > 1e-4


def test_lgb_predict_gamma_has_no_scalar():
    rng = np.random.default_rng(2)
    rv = np.full(600, 1e-3)
    y = np.log(rv + h.EPS) + rng.normal(0, 1, 600)
    x, fit, tail, x_va, params = lgb_toy(rv)
    params["objective"] = "gamma"
    f, it, ft = h.lgb_predict(x, y, rv, fit, tail, x_va, params, 50, 10)
    assert f.shape == (100,) and it >= 1
    assert np.isfinite(f).all() and (f > 0).all()
    np.testing.assert_allclose(f, np.full(100, 1e-3 + h.EPS), rtol=1e-3)
    np.testing.assert_allclose(ft, np.full(tail.sum(), 1e-3 + h.EPS), rtol=1e-3)


def test_lgb_predict_categorical_indices():
    rng = np.random.default_rng(3)
    rv = rng.uniform(1e-4, 2e-3, 600)
    x, fit, tail, x_va, params = lgb_toy(rv)
    x[:, 2] = rng.integers(0, 4, 600)
    x_va[:, 2] = rng.integers(0, 4, 100)
    for obj in ["regression", "gamma"]:
        params["objective"] = obj
        f, _, _ = h.lgb_predict(x, np.log(rv + h.EPS), rv, fit, tail, x_va, params, 30, 10, categorical=[2])
        assert np.isfinite(f).all() and (f > 0).all()


def test_lgb_predict_init_tracks_base():
    rng = np.random.default_rng(4)
    rv = rng.uniform(1e-4, 2e-3, 600)
    x, fit, tail, x_va, params = lgb_toy(rv)
    b = np.exp(rng.normal(-6.5, 0.5, 600))
    b_va = np.exp(rng.normal(-6.5, 0.5, 100))
    params["objective"] = "gamma"
    init = (b[fit], b[tail], b_va)
    f, it, ft = h.lgb_predict(x, np.log(rv + h.EPS), rv, fit, tail, x_va, params, 50, 10, init=init)
    assert f.shape == (100,) and ft.shape == (tail.sum(),)
    assert np.isfinite(f).all() and (f > 0).all() and np.isfinite(ft).all() and (ft > 0).all()
    params["learning_rate"] = 1e-6
    f, it, ft = h.lgb_predict(x, np.log(rv + h.EPS), rv, fit, tail, x_va, params, 2, 10, init=init)
    np.testing.assert_allclose(f, b_va, rtol=0.05)
    np.testing.assert_allclose(ft, b[tail], rtol=0.05)


def test_lgb_predict_init_needs_gamma():
    rng = np.random.default_rng(5)
    rv = rng.uniform(1e-4, 2e-3, 600)
    x, fit, tail, x_va, params = lgb_toy(rv)
    init = (np.full(fit.sum(), 1e-3), np.full(tail.sum(), 1e-3), np.full(100, 1e-3))
    with pytest.raises(ValueError):
        h.lgb_predict(x, np.log(rv + h.EPS), rv, fit, tail, x_va, params, 5, 5, init=init)


def test_bases_match_baselines(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    btr, bva = h.bases(w, panel, tr, va)
    assert list(btr.columns) == ["garch", "ewma", "har_pooled"] and list(bva.columns) == list(btr.columns)
    assert btr.index.equals(panel.index[tr]) and bva.index.equals(panel.index[va])
    np.testing.assert_allclose(bva["garch"].to_numpy(), h.bl_garch(w, panel, tr, va), rtol=1e-6)
    np.testing.assert_allclose(bva["har_pooled"].to_numpy(), h.bl_har_pooled(panel, tr, va))
    np.testing.assert_array_equal(bva["ewma"].to_numpy(), panel["ewma5"].to_numpy()[va])
    np.testing.assert_array_equal(btr["ewma"].to_numpy(), panel["ewma5"].to_numpy()[tr])
    for b in [btr, bva]:
        assert np.isfinite(b.to_numpy()).all() and (b.to_numpy() > 0).all()


def test_load_holdout_dev_guard_and_truncation(tmp_path, close, monkeypatch):
    path = tmp_path / "raw.parquet"
    toy_long(close).to_parquet(path)
    monkeypatch.delenv("VOLRISK_HOLDOUT_DEV", raising=False)
    with pytest.raises(RuntimeError, match="holdout development reads are locked"):
        h.load_holdout_dev(str(path))
    monkeypatch.setenv("VOLRISK_HOLDOUT_DEV", "0")
    with pytest.raises(RuntimeError, match="holdout development reads are locked"):
        h.load_holdout_dev(str(path))
    monkeypatch.delenv("VOLRISK_HOLDOUT_DEV")
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "1")
    with pytest.raises(RuntimeError, match="holdout development reads are locked"):
        h.load_holdout_dev(str(path))
    monkeypatch.setenv("VOLRISK_HOLDOUT_DEV", "1")
    full = h.load_holdout_dev(str(path))
    assert full["aclose"].index.equals(close.index)
    idx = sessions("2020-08-03", "2021-03-31")
    cut = h.load_holdout_dev(str(path), idx)
    assert sorted(cut) == sorted(full)
    for k in full:
        assert cut[k].index.equals(idx)
        pd.testing.assert_frame_equal(cut[k], full[k].loc[idx])
    with pytest.raises(ValueError):
        h.load_holdout_dev(str(path), sessions("2020-01-02", "2021-03-31"))


def test_run_baselines_columns(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    out = h.run_baselines(w, panel, tr, va)
    assert list(out.columns) == ["rv5", "rv22", "ewma", "har_ticker", "har_pooled", "garch", "lgb_har"]
    assert out.index.equals(panel.index[va])
    assert np.isfinite(out.to_numpy()).all() and (out.to_numpy() > 0).all()


def test_cal_design_columns_and_buckets():
    since = [0, 5, 6, 21, 22, 42, 43, 63, 64, 130]
    n = len(since)
    idx = pd.MultiIndex.from_product([pd.date_range("2020-01-01", periods=n), ["AAA"]], names=["date", "ticker"])
    panel = pd.DataFrame({"y": 0.0, "rv_fwd": 1.0}, index=idx)
    X = pd.DataFrame({"lrv1": 1.0, "lrv5": 2.0, "lrv22": 3.0, "lvix": 4.0, "er5_est": 1.0, "since_er": since}, index=idx)
    x = h.cal_design(panel, X)
    assert x.shape == (n, 1 + 5 + 4)
    assert (x[:, 0] == 1).all() and (x[:, 1:6] == [1, 2, 3, 4, 1]).all()
    want = np.zeros((n, 4))
    for i, b in enumerate([0, 0, 1, 1, 2, 2, 3, 3, -1, -1]):
        if b >= 0:
            want[i, b] = 1
    assert (x[:, 6:] == want).all()


def test_har_cal_recovers_an_exactly_linear_target():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=80)
    idx = pd.MultiIndex.from_product([dates, ["AAA", "BBB", "CCC"]], names=["date", "ticker"])
    n = len(idx)
    X = pd.DataFrame({"lrv1": rng.normal(size=n), "lrv5": rng.normal(size=n), "lrv22": rng.normal(size=n), "lvix": rng.normal(size=n), "er5_est": rng.integers(0, 2, n).astype(float), "since_er": rng.integers(0, 130, n)}, index=idx)
    panel = pd.DataFrame({"y": 0.0, "rv_fwd": 0.0}, index=idx)
    x = h.cal_design(panel, X)
    beta = rng.normal(size=x.shape[1]) * 0.3
    y = x @ beta
    panel["y"] = y
    panel["rv_fwd"] = np.exp(y) - h.EPS
    train = np.asarray(idx.get_level_values("date") < dates[60])
    f = h.bl_har_cal(panel, X, train, ~train)
    np.testing.assert_allclose(f, np.exp(y[~train]), rtol=1e-8)


def cal_x(panel, lvix=0.5, er=0.0, since=130):
    return pd.DataFrame({"lrv1": panel["lrv1"], "lrv5": panel["lrv5"], "lrv22": panel["lrv22"], "lpk1": panel["lrv1"], "lpk5": panel["lrv5"], "lpk22": panel["lrv22"], "lvix": lvix, "er5_est": er, "since_er": since}, index=panel.index)


def test_har_cal_matches_har_pooled_when_extras_are_inert(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    f = h.bl_har_cal(panel, cal_x(panel), tr, va)
    np.testing.assert_allclose(f, h.bl_har_pooled(panel, tr, va), rtol=1e-8)


def test_har_cal_recovers_shifted_target(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    rng = np.random.default_rng(0)
    X = cal_x(panel)
    X["lvix"] = rng.normal(size=len(X))
    X["since_er"] = rng.integers(0, 130, len(X))
    x = h.cal_design(panel, X)
    y = x @ (rng.normal(size=x.shape[1]) * 0.1) + np.where((X["since_er"] >= 6) & (X["since_er"] <= 21), 1.0, 0.0) + 0.5 * X["lvix"].to_numpy()
    shifted = panel.assign(y=y, rv_fwd=np.exp(y) - h.EPS)
    np.testing.assert_allclose(h.bl_har_cal(shifted, X, tr, va), np.exp(y[va]), rtol=1e-8)


def test_run_baselines_with_x_appends_har_cal(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    plain = h.run_baselines(w, panel, tr, va)
    X = cal_x(panel)
    X[h.RANGE] = X[h.RANGE] * 0.9 + 0.1
    out = h.run_baselines(w, panel, tr, va, X)
    assert list(out.columns) == h.COLS + ["har_cal", "har_range"]
    assert np.isfinite(out.to_numpy()).all() and (out.to_numpy() > 0).all()
    pd.testing.assert_frame_equal(out[h.COLS], plain)
    np.testing.assert_array_equal(out["har_cal"].to_numpy(), h.bl_har_cal(panel, X, tr, va))
    np.testing.assert_array_equal(out["har_range"].to_numpy(), h.bl_har_range(panel, X, tr, va))


def test_har_range_matches_har_pooled_on_the_same_regressors(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    f = h.bl_har_range(panel, cal_x(panel), tr, va)
    np.testing.assert_allclose(f, h.bl_har_pooled(panel, tr, va), rtol=1e-8)


def test_har_range_recovers_an_exactly_linear_target(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(len(panel), 3)), index=panel.index, columns=h.RANGE)
    x = h.fe_design(panel, X, h.RANGE)
    y = x @ (rng.normal(size=x.shape[1]) * 0.3)
    lin = panel.assign(y=y, rv_fwd=np.exp(y) - h.EPS)
    np.testing.assert_allclose(h.bl_har_range(lin, X, tr, va), np.exp(y[va]), rtol=1e-8)


def test_har_range_is_finite_and_positive(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    f = h.bl_har_range(panel, cal_x(panel), tr, va)
    assert f.shape == (va.sum(),) and np.isfinite(f).all() and (f > 0).all()


def test_fe_design_is_dummies_then_columns():
    idx = pd.MultiIndex.from_product([pd.date_range("2020-01-01", periods=2), ["BBB", "AAA"]], names=["date", "ticker"])
    panel = pd.DataFrame({"y": 0.0}, index=idx)
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [5, 6, 7, 8]}, index=idx)
    x = h.fe_design(panel, X, ["b", "a"])
    assert x.shape == (4, 4)
    np.testing.assert_array_equal(x[:, :2], [[0, 1], [1, 0], [0, 1], [1, 0]])
    np.testing.assert_array_equal(x[:, 2:], [[5, 1], [6, 2], [7, 3], [8, 4]])


def test_bases_with_x_appends_har_cal(big):
    w, panel = big
    _, tr, va = h.folds(panel, [2018])[0]
    X = cal_x(panel)
    X["lvix"] = np.random.default_rng(1).normal(size=len(X))
    plain_tr, plain_va = h.bases(w, panel, tr, va)
    btr, bva = h.bases(w, panel, tr, va, X)
    assert list(btr.columns) == ["garch", "ewma", "har_pooled", "har_cal"] and list(bva.columns) == list(btr.columns)
    pd.testing.assert_frame_equal(btr[plain_tr.columns], plain_tr)
    pd.testing.assert_frame_equal(bva[plain_va.columns], plain_va)
    np.testing.assert_array_equal(bva["har_cal"].to_numpy(), h.bl_har_cal(panel, X, tr, va))
    x, b, c = h.har_cal_fit(panel, X, tr)
    np.testing.assert_array_equal(btr["har_cal"].to_numpy(), (c * np.exp(x @ b))[tr])
    for z in [btr, bva]:
        assert np.isfinite(z.to_numpy()).all() and (z.to_numpy() > 0).all()


def test_load_fresh_guard_and_log(tmp_path, close, monkeypatch):
    path = tmp_path / "raw.parquet"
    toy_long(close).to_parquet(path)
    log = tmp_path / "logs" / "fresh_reads.log"
    monkeypatch.delenv("VOLRISK_FRESH_CONFIRMATION", raising=False)
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "1")
    with pytest.raises(RuntimeError, match="fresh universe reads are locked"):
        h.load_fresh(str(path), log)
    monkeypatch.setenv("VOLRISK_FRESH_CONFIRMATION", "0")
    with pytest.raises(RuntimeError, match="fresh universe reads are locked"):
        h.load_fresh(str(path), log)
    assert not log.exists()
    monkeypatch.setenv("VOLRISK_FRESH_CONFIRMATION", "1")
    out = h.load_fresh(str(path), log)
    assert sorted(out) == sorted(h.load_wide(str(path)))
    assert list(out["aclose"].columns) == ["AAA", "MMM", "ZZZ"]
    h.load_fresh(str(path), log)
    lines = log.read_text().splitlines()
    assert len(lines) == 2
    for line in lines:
        stamp, argv, logged = line.split("\t")
        assert pd.Timestamp(stamp).tzinfo is not None and argv == " ".join(sys.argv) and logged == str(path)
