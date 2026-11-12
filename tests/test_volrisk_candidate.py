import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from pipeline.data import sessions
from volrisk import candidate, harness

NAMES = ["lrv1", "lrv5", "lrv22", "lrv66", "lrv252", "labs5", "labs22", "lpk1", "lpk5", "lpk22", "lgk5", "lgk22", "lrs5", "lrs22", "lgap5", "lgap22", "gap_share22", "r1", "r5", "r22", "lvol1_22", "lvol5_22", "mkt_r1", "mkt_lrv5", "mkt_lrv22", "disp1", "disp5", "beta252", "lidio252", "lvix", "dlvix5", "vrp22", "spx_lrv5", "spx_lrv22", "spx_lpk5", "dow", "month", "span_days", "since_er"]
EXTRA_NAMES = ["ticker_id", "lsv_neg5", "lsv_neg22", "lsv_pos5", "lsv_pos22", "lrq22", "harq1", "to_er_est", "er5_est"]
COLS = ["AAA", "BBB", "CCC"]
CHEAP = candidate.merge(candidate.CONFIG, {"params.min_data_in_leaf": 20, "rounds": 30, "early_stop": 5})
EVERY = candidate.merge(CHEAP, {"extras.ticker_id": True, "extras.semivar": True, "extras.quarticity": True, "extras.to_er_est": True})


@pytest.fixture(scope="module")
def toy():
    idx = sessions("2018-01-02", "2021-06-30")
    n = len(idx)
    rng = np.random.default_rng(0)
    scale = (1 + np.sin(np.arange(n) / 30))[:, None]
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)) * scale, axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.003, (n, 3)))
    high = np.maximum(open_, close) * np.exp(rng.uniform(0, 0.01, (n, 3)))
    low = np.minimum(open_, close) * np.exp(-rng.uniform(0, 0.01, (n, 3)))
    vol = rng.uniform(1e6, 2e6, (n, 3))
    wide = {k: pd.DataFrame(v, index=idx, columns=COLS) for k, v in [("aopen", open_), ("ahigh", high), ("alow", low), ("aclose", close), ("volume", vol)]}
    spx = 3000 * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
    ext = pd.DataFrame({"vix_close": 15 + 5 * np.sin(np.arange(n) / 50), "spx_high": spx * 1.004, "spx_low": spx * 0.996, "spx_close": spx}, index=idx)
    return wide, ext, harness.build_panel(wide)


@pytest.fixture
def events(tmp_path):
    ev = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "AAA", "BBB", "ZZZ"],
        "accepted_et": ["2020-06-10 17:00:00", "2020-07-01 10:00:00", "2020-09-15 10:00:00", "2020-10-20 09:30:00", "2020-03-02 08:00:00", "2020-03-02 08:00:00"],
        "items": ["9.01,2.02", "8.01", "2.02", "2.02,9.01", "2.02", "2.02"]
    })
    path = tmp_path / "events.parquet"
    ev.to_parquet(path)
    return path


@pytest.fixture
def filings(tmp_path):
    ev = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "BBB", "CCC", "AAA"],
        "accepted_et": ["2019-09-12 16:30:00", "2019-11-14 08:00:00", "2020-08-20 17:00:00", "2019-09-12 07:00:00", "2019-11-28 10:00:00", "2019-10-03 10:00:00"],
        "items": ["2.02", "2.02,9.01", "2.02", "2.02", "2.02", "8.01"]
    })
    path = tmp_path / "filings.parquet"
    ev.to_parquet(path)
    return path


def load_runner():
    spec = importlib.util.spec_from_file_location("run_vol", Path(__file__).resolve().parents[1] / "scripts" / "run_vol.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_features_align_and_names(toy, events):
    wide, ext, panel = toy
    X = candidate.features(wide, ext, panel, events)
    assert X.index.equals(panel.index)
    assert list(X.columns) == NAMES + EXTRA_NAMES == candidate.ALL
    assert candidate.columns(candidate.CONFIG) == NAMES
    assert np.isfinite(X.to_numpy(float)).all()
    assert (X["dow"].between(0, 4)).all() and X["span_days"].between(5, 9).all()


def test_features_match_hand_values(toy, events):
    wide, ext, panel = toy
    X = candidate.features(wide, ext, panel, events)
    t, k = panel.index[400]
    p = panel["pos"].iloc[400]
    r = np.log(wide["aclose"][k] / wide["aclose"][k].shift(1)).to_numpy()
    assert X["lrv5"].iloc[400] == pytest.approx(np.log((r[p - 4:p + 1] ** 2).sum() + harness.EPS))
    assert X["lrv252"].iloc[400] == pytest.approx(np.log((5 / 252) * (r[p - 251:p + 1] ** 2).sum() + harness.EPS))
    assert X["r22"].iloc[400] == pytest.approx(r[p - 21:p + 1].sum())
    h, l = wide["ahigh"][k].iloc[p], wide["alow"][k].iloc[p]
    assert X["lpk1"].iloc[400] == pytest.approx(np.log(5 * np.log(h / l) ** 2 / (4 * np.log(2)) + harness.EPS))
    g = np.log(wide["aopen"][k].iloc[p - 4:p + 1].to_numpy() / wide["aclose"][k].iloc[p - 5:p].to_numpy())
    assert X["lgap5"].iloc[400] == pytest.approx(np.log(5 * (g**2).mean() + harness.EPS))
    assert X["vrp22"].iloc[400] == pytest.approx(np.log((ext["vix_close"].iloc[p] / 100) ** 2 * 5 / 252 + harness.EPS) - X["lrv22"].iloc[400])
    d = wide["aclose"].index
    assert X["span_days"].iloc[400] == (d[p + 5] - d[p + 1]).days + 1


def test_features_ignore_data_after_origin(toy, events):
    wide, ext, panel = toy
    idx = wide["aclose"].index
    cut = 600
    w2 = {k: v.copy() for k, v in wide.items()}
    for v in w2.values():
        v.iloc[cut + 1:] *= 1.1
    e2 = ext.copy()
    e2.iloc[cut + 1:] *= 1.2
    X = candidate.features(wide, ext, panel, events)
    X2 = candidate.features(w2, e2, panel, events)
    before = X.index.get_level_values("date") <= idx[cut]
    assert before.any() and (~before).any()
    assert_frame_equal(X[before], X2[before], rtol=1e-9, atol=1e-12)
    assert not np.allclose(X[~before]["lrv1"], X2[~before]["lrv1"])


def test_l5_at_five_sessions_is_the_original_formula():
    x = np.array([0.0, 1e-8, 3e-5, 0.02, 1.5])
    assert harness.H == 5 and harness.EPS == 1e-6
    assert np.array_equal(candidate.l5(x), np.log(5 * x + 1e-6))


def test_horizon_22_rescales_the_variance_features(toy, filings, monkeypatch):
    wide, ext, panel5 = toy
    X5 = candidate.features(wide, ext, panel5, filings)
    monkeypatch.setenv("VOLRISK_H", "22")
    importlib.reload(harness)
    importlib.reload(candidate)
    try:
        assert harness.H == 22 and harness.EPS == pytest.approx(4.4e-6)
        panel = harness.build_panel(wide)
        X = candidate.features(wide, ext, panel, filings)
        k = 400
        t = panel.index[k][1]
        p = panel["pos"].iloc[k]
        idx = wide["aclose"].index
        r = np.log(wide["aclose"][t] / wide["aclose"][t].shift(1)).to_numpy()
        g = np.log(wide["aopen"][t].to_numpy() / wide["aclose"][t].shift(1).to_numpy()) ** 2
        assert X["lrv1"].iloc[k] == pytest.approx(np.log(22 * r[p] ** 2 + 4.4e-6))
        assert X["lrv22"].iloc[k] == pytest.approx(np.log(22 * np.mean(r[p - 21:p + 1] ** 2) + 4.4e-6))
        assert X["span_days"].iloc[k] == (idx[p + 22] - idx[p + 1]).days + 1
        assert (X["span_days"] >= 30).all()
        assert X["vrp22"].iloc[k] == pytest.approx(np.log((ext["vix_close"].iloc[p] / 100) ** 2 * 22 / 252 + 4.4e-6) - X["lrv22"].iloc[k])
        assert X["gap_share22"].iloc[k] == pytest.approx(np.mean(g[p - 21:p + 1]) / (np.mean(r[p - 21:p + 1] ** 2) + 4.4e-6 / 22))
        assert (X["er5_est"] == (X["to_er_est"] <= 5)).all()
        s = X["to_er_est"].unstack("ticker")
        e = X["er5_est"].unstack("ticker")
        assert s.loc["2020-09-09", "BBB"] == 1 and e.loc["2020-09-09", "BBB"] == 1
        assert s.loc["2020-09-01", "BBB"] == 6 and e.loc["2020-09-01", "BBB"] == 0
        both = X5.index.intersection(X.index)
        assert X5.loc[both, ["to_er_est", "er5_est", "since_er"]].equals(X.loc[both, ["to_er_est", "er5_est", "since_er"]])
    finally:
        monkeypatch.delenv("VOLRISK_H")
        importlib.reload(harness)
        importlib.reload(candidate)
    assert harness.H == 5 and harness.EPS == 1e-6
    assert candidate.features(wide, ext, panel5, filings).equals(X5)


@pytest.mark.filterwarnings("ignore:divide by zero")
def test_non_finite_features_become_nan(toy, events):
    wide, ext, panel = toy
    z, f = 400, 500
    w2 = {k: v.copy() for k, v in wide.items()}
    w2["volume"].iloc[z:z + 5, 0] = 0.0
    for k in ["aopen", "ahigh", "alow"]:
        w2[k].iloc[f, 1] = w2["aclose"].iloc[f, 1]
    X0 = candidate.features(wide, ext, panel, events)
    X = candidate.features(w2, ext, panel, events)
    idx = wide["aclose"].index
    assert not np.isinf(X.to_numpy(float)).any()
    assert X.isna().sum().sum() == 6
    assert X0.isna().sum().sum() == 0
    dates = X.index.get_level_values("date")
    tk = X.index.get_level_values("ticker")
    hit = np.asarray((tk == "AAA") & (dates >= idx[z]) & (dates <= idx[z + 4]))
    assert X["lvol1_22"].isna().to_numpy().tolist() == hit.tolist()
    assert X.index[X["lvol5_22"].isna().to_numpy()].tolist() == [(idx[z + 4], "AAA")]
    assert_frame_equal(X[tk == "CCC"], X0[tk == "CCC"])
    aaa = np.asarray(tk == "AAA")
    keep = [c for c in X.columns if not c.startswith("lvol")]
    assert_frame_equal(X.loc[aaa, keep], X0.loc[aaa, keep])
    far = aaa & np.asarray((dates < idx[z]) | (dates >= idx[z + 26]))
    assert_frame_equal(X[far], X0[far])
    bbb = np.asarray(tk == "BBB")
    assert_frame_equal(X[bbb & np.asarray(dates < idx[f])], X0[bbb & np.asarray(dates < idx[f])])
    assert_frame_equal(X.loc[bbb, [c for c in X.columns if c.startswith("lvol")]], X0.loc[bbb, [c for c in X.columns if c.startswith("lvol")]])
    assert np.isfinite(X.loc[bbb & np.asarray(dates == idx[f]), ["lpk1", "lgk5", "lrs5"]].to_numpy(float)).all()


def test_since_er_counts_filing_day_and_ignores_future(toy, events):
    wide, ext, panel = toy
    X = candidate.features(wide, ext, panel, events)
    idx = wide["aclose"].index
    s = X["since_er"].unstack("ticker")
    pos = lambda d: idx.get_loc(pd.Timestamp(d))
    assert s.loc["2020-06-09", "AAA"] == 130
    assert s.loc["2020-06-10", "AAA"] == 0
    assert s.loc["2020-06-15", "AAA"] == pos("2020-06-15") - pos("2020-06-10")
    assert s.loc["2020-09-14", "AAA"] == pos("2020-09-14") - pos("2020-06-10")
    assert s.loc["2020-09-15", "AAA"] == 0
    assert s.loc["2020-09-16", "AAA"] == 1
    assert s.loc["2020-10-19", "AAA"] == pos("2020-10-19") - pos("2020-09-15")
    assert s.loc["2020-10-20", "AAA"] == 0
    assert s.loc["2020-03-02", "BBB"] == 0
    assert s.loc["2020-12-31", "BBB"] == 130
    assert (s["CCC"] == 130).all()


def test_merge_dotted_keys_and_isolation():
    cfg = candidate.merge(candidate.CONFIG, {"params.num_leaves": 63, "params.max_bin": 63, "groups.vix": False, "extras.to_er_est": True, "avg_with": ["garch"], "model": "ridge"})
    assert cfg["params"]["num_leaves"] == 63 and cfg["params"]["max_bin"] == 63
    assert cfg["groups"]["vix"] is False and cfg["extras"]["to_er_est"] is True
    assert cfg["avg_with"] == ["garch"] and cfg["model"] == "ridge"
    assert candidate.CONFIG["params"]["num_leaves"] == 31 and "max_bin" not in candidate.CONFIG["params"]
    assert candidate.CONFIG["groups"]["vix"] is True and candidate.CONFIG["avg_with"] == []
    assert cfg["params"] is not candidate.CONFIG["params"]
    with pytest.raises(KeyError):
        candidate.merge(candidate.CONFIG, {"groups.nope": True})
    with pytest.raises(KeyError):
        candidate.merge(candidate.CONFIG, {"nope": 1})


def test_columns_for_configs():
    assert candidate.columns(candidate.CONFIG) == NAMES
    assert candidate.columns(EVERY) == NAMES + EXTRA_NAMES
    cfg = candidate.merge(candidate.CONFIG, {"groups.vix": False, "groups.range": False, "groups.calendar": False})
    assert candidate.columns(cfg) == [c for c in NAMES if c not in candidate.GROUPS["vix"] + candidate.GROUPS["range"] + candidate.GROUPS["calendar"]]
    only = {f"groups.{g}": False for g in candidate.GROUPS} | {"groups.volume": True, "extras.semivar": True, "extras.ticker_id": True}
    assert candidate.columns(candidate.merge(candidate.CONFIG, only)) == ["lvol1_22", "lvol5_22", "ticker_id", "lsv_neg5", "lsv_neg22", "lsv_pos5", "lsv_pos22"]


def test_semivar_quarticity_and_ticker_id_by_hand(toy, events):
    wide, ext, panel = toy
    X = candidate.features(wide, ext, panel, events)
    k = 400
    t = panel.index[k][1]
    p = panel["pos"].iloc[k]
    r = np.log(wide["aclose"][t] / wide["aclose"][t].shift(1)).to_numpy()
    w5, w22 = r[p - 4:p + 1], r[p - 21:p + 1]
    eps = harness.EPS
    assert X["lsv_neg5"].iloc[k] == pytest.approx(np.log(5 * np.mean(w5**2 * (w5 < 0)) + eps))
    assert X["lsv_pos5"].iloc[k] == pytest.approx(np.log(5 * np.mean(w5**2 * (w5 > 0)) + eps))
    assert X["lsv_neg22"].iloc[k] == pytest.approx(np.log((5 / 22) * np.sum(w22[w22 < 0] ** 2) + eps))
    assert X["lsv_pos22"].iloc[k] == pytest.approx(np.log((5 / 22) * np.sum(w22[w22 > 0] ** 2) + eps))
    split = np.exp(X["lsv_neg22"].iloc[k]) + np.exp(X["lsv_pos22"].iloc[k]) - 2 * eps
    assert split == pytest.approx(np.exp(X["lrv22"].iloc[k]) - eps)
    assert X["lrq22"].iloc[k] == pytest.approx(np.log(5 * np.mean(w22**4) + eps**2))
    assert X["harq1"].iloc[k] == pytest.approx(np.sqrt(np.mean(w22**4)) * (5 * r[p] ** 2 + eps))
    assert (X["ticker_id"].to_numpy() == pd.Index(COLS).get_indexer(panel.index.get_level_values("ticker"))).all()


def test_to_er_est_by_hand(toy, filings):
    wide, ext, panel = toy
    X = candidate.features(wide, ext, panel, filings)
    s = X["to_er_est"].unstack("ticker")
    e = X["er5_est"].unstack("ticker")
    cases = [
        ("BBB", "2019-09-11", 130),
        ("BBB", "2019-09-12", 130),
        ("BBB", "2020-09-01", 6),
        ("BBB", "2020-09-02", 5),
        ("BBB", "2020-09-03", 4),
        ("BBB", "2020-09-08", 2),
        ("BBB", "2020-09-09", 1),
        ("BBB", "2020-09-10", 130),
        ("AAA", "2019-11-13", 130),
        ("AAA", "2020-09-09", 1),
        ("AAA", "2020-09-10", 45),
        ("AAA", "2020-09-16", 41),
        ("AAA", "2020-11-12", 130),
        ("CCC", "2019-11-27", 130),
        ("CCC", "2020-11-23", 3),
        ("CCC", "2020-11-25", 1)
    ]
    for tk, d, want in cases:
        assert s.loc[d, tk] == want, (tk, d)
        assert e.loc[d, tk] == float(want <= 5), (tk, d)
    assert s.loc["2018-12-31":"2019-09-11", "CCC"].eq(130).all()


def test_to_er_est_ignores_filings_after_origin(toy, filings, tmp_path):
    wide, ext, panel = toy
    full = pd.read_parquet(filings)
    cut = tmp_path / "cut.parquet"
    full[pd.to_datetime(full["accepted_et"]) <= "2019-11-13 23:59:59"].to_parquet(cut)
    a = candidate.features(wide, ext, panel, filings)[["to_er_est", "er5_est"]]
    b = candidate.features(wide, ext, panel, cut)[["to_er_est", "er5_est"]]
    old = a.index.get_level_values("date") <= "2019-11-13"
    assert_frame_equal(a[old], b[old])
    assert not a[~old].equals(b[~old])


def build(feats, panel, idx, cfg):
    dates = panel.index.get_level_values("date")
    tr = np.asarray(dates <= idx[690])
    va = np.asarray(dates >= idx[700])
    X = feats[candidate.columns(cfg)]
    return X[tr], panel["y"].to_numpy()[tr], panel["rv_fwd"].to_numpy()[tr], dates[tr], X[va], va.sum()


CASES = {
    "lgb": {},
    "gamma": {"loss": "gamma"},
    "lgb_ticker": {"extras.ticker_id": True},
    "ridge": {"model": "ridge", "extras.ticker_id": True, "extras.semivar": True, "extras.to_er_est": True},
    "har_vix": {"model": "har_vix", "extras.ticker_id": True},
    "resid_lgb": {"model": "resid_lgb", "extras.ticker_id": True},
    "mlp": {"model": "mlp", "extras.ticker_id": True, "mlp.epochs": 3, "mlp.batch": 256, "mlp.patience": 2}
}


@pytest.fixture(scope="module")
def feats(toy, tmp_path_factory):
    wide, ext, panel = toy
    path = tmp_path_factory.mktemp("ev") / "events.parquet"
    pd.DataFrame({"ticker": ["AAA", "BBB"], "accepted_et": ["2019-06-10 17:00:00", "2019-07-02 08:00:00"], "items": ["2.02", "2.02"]}).to_parquet(path)
    return candidate.features(wide, ext, panel, path)


@pytest.mark.parametrize("name", list(CASES))
def test_fit_predict_positive_and_finite(toy, feats, name):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, CASES[name])
    X_tr, y, rv, dates, X_va, n = build(feats, panel, wide["aclose"].index, cfg)
    f, info = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0)
    assert f.shape == (n,)
    assert np.isfinite(f).all() and (f > 0).all()
    if name == "ridge":
        assert info["alpha"] in cfg["ridge_alphas"]
    elif name == "mlp":
        assert 1 <= info["epochs"] <= 3
    elif name != "har_vix":
        assert info["best_iter"] >= 1


def test_mlp_is_deterministic_for_a_seed(toy, feats):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, CASES["mlp"])
    args = build(feats, panel, wide["aclose"].index, cfg)
    f1, _ = candidate.fit_predict(*args[:5], cfg, 3)
    f2, _ = candidate.fit_predict(*args[:5], cfg, 3)
    f3, _ = candidate.fit_predict(*args[:5], cfg, 4)
    assert np.array_equal(f1, f2)
    assert not np.allclose(f1, f3)


def test_har_vix_and_resid_need_ticker_id(toy, feats):
    wide, ext, panel = toy
    for model in ["har_vix", "resid_lgb"]:
        cfg = candidate.merge(CHEAP, {"model": model})
        X_tr, y, rv, dates, X_va, n = build(feats, panel, wide["aclose"].index, cfg)
        with pytest.raises(ValueError):
            candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0)


def test_har_vix_recovers_an_exact_linear_target():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2019-01-01", periods=400)
    n = 2 * len(days)
    X = pd.DataFrame({"ticker_id": np.tile([0, 1], len(days)), "lrv1": rng.normal(-8, 1, n), "lrv5": rng.normal(-8, 1, n), "lrv22": rng.normal(-8, 1, n), "lvix": rng.normal(3, 0.3, n)})
    y = np.array([0.5, -0.2])[X["ticker_id"]] + 0.3 * X["lrv1"] + 0.2 * X["lrv5"] + 0.4 * X["lrv22"] - 0.05 * X["lvix"]
    rv = 2 * np.exp(y) - harness.EPS
    cfg = candidate.merge(candidate.CONFIG, {"model": "har_vix"})
    f, _ = candidate.fit_predict(X.iloc[:600], y.to_numpy()[:600], rv.to_numpy()[:600], np.repeat(days, 2)[:600], X.iloc[600:], cfg, 0)
    assert f == pytest.approx(2 * np.exp(y.to_numpy()[600:]), rel=1e-6)


def test_avg_with_averages_final_forecasts(toy, feats):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, CASES["har_vix"])
    X_tr, y, rv, dates, X_va, n = build(feats, panel, wide["aclose"].index, cfg)
    base = pd.DataFrame({"har_pooled": np.linspace(1e-4, 5e-4, n), "garch": np.linspace(3e-4, 1e-4, n)})
    f0, _ = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0)
    one, _ = candidate.fit_predict(X_tr, y, rv, dates, X_va, candidate.merge(cfg, {"avg_with": ["garch"]}), 0, base)
    both, _ = candidate.fit_predict(X_tr, y, rv, dates, X_va, candidate.merge(cfg, {"avg_with": ["har_pooled", "garch"]}), 0, base)
    assert one == pytest.approx((f0 + base["garch"].to_numpy()) / 2)
    assert both == pytest.approx((f0 + base["har_pooled"].to_numpy() + base["garch"].to_numpy()) / 3)


def toy_bases(panel, idx):
    dates = panel.index.get_level_values("date")
    b = pd.DataFrame({"garch": panel["rv22_5"].to_numpy() + 1e-5, "ewma": panel["ewma5"].to_numpy() + 1e-5, "har_pooled": panel["rv5"].to_numpy() + 1e-5}, index=panel.index)
    return b[np.asarray(dates <= idx[690])], b[np.asarray(dates >= idx[700])]


def run3(toy, feats, over, **kw):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, over)
    X_tr, y, rv, dates, X_va, n = build(feats, panel, wide["aclose"].index, cfg)
    btr, bva = toy_bases(panel, wide["aclose"].index)
    return candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0, base_va=bva, base_tr=btr, **kw), bva, btr, (X_tr, y, rv, dates, X_va)


def test_merge_accepts_phase3_keys():
    cfg = candidate.merge(candidate.CONFIG, {"base": "garch", "base_feature": True, "blend_with": "garch", "blend_grid": [0.0, 1.0]})
    assert cfg["base"] == "garch" and cfg["base_feature"] is True and cfg["blend_with"] == "garch" and cfg["blend_grid"] == [0.0, 1.0]
    assert candidate.CONFIG["base"] is None and candidate.CONFIG["blend_with"] is None and len(candidate.CONFIG["blend_grid"]) == 11


def test_base_path_stays_at_the_base_when_trees_are_suppressed(toy, feats):
    for base in ["garch", "ewma", "har_pooled"]:
        (f, info), bva, _, _ = run3(toy, feats, {"loss": "gamma", "base": base, "rounds": 1, "params.learning_rate": 1e-6})
        assert np.isfinite(f).all() and (f > 0).all()
        assert f == pytest.approx(bva[base].to_numpy(), rel=1e-3)
        assert info["base"] == base and info["best_iter"] >= 1


def test_base_path_with_real_trees_is_positive(toy, feats):
    (f, info), _, _, _ = run3(toy, feats, {"loss": "gamma", "base": "ewma", "extras.to_er_est": True})
    assert np.isfinite(f).all() and (f > 0).all()


def test_base_needs_gamma_lgb_and_bases(toy, feats):
    for over in [{"base": "garch"}, {"base": "garch", "loss": "gamma", "model": "ridge"}]:
        with pytest.raises(ValueError):
            run3(toy, feats, over)
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, {"loss": "gamma", "base": "garch"})
    X_tr, y, rv, dates, X_va, n = build(feats, panel, wide["aclose"].index, cfg)
    with pytest.raises(ValueError):
        candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0)


def test_base_feature_appends_lbase_last(toy, feats, monkeypatch):
    seen = []
    real = harness.lgb_predict

    def spy(x, *a, **k):
        seen.append(x)
        return real(x, *a, **k)

    monkeypatch.setattr(harness, "lgb_predict", spy)
    over = {"loss": "gamma", "base": "ewma", "rounds": 1}
    run3(toy, feats, over)
    (_, _), _, btr, (X_tr, _, _, _, _) = run3(toy, feats, over | {"base_feature": True})
    assert seen[0].shape[1] == X_tr.shape[1] and seen[1].shape[1] == X_tr.shape[1] + 1
    assert seen[1][:, -1] == pytest.approx(np.log(btr["ewma"].to_numpy()))


def test_blend_picks_w_from_the_grid_on_the_tail(toy, feats):
    wide, ext, panel = toy
    over = {"model": "har_vix", "extras.ticker_id": True, "blend_with": "garch", "blend_grid": [0.0, 1.0]}
    (f0, i0), bva, btr, (X_tr, y, rv, dates, X_va) = run3(toy, feats, over)
    cfg = candidate.merge(CHEAP, over)
    perfect = btr.assign(garch=rv + harness.EPS)
    f, info = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0, base_va=bva, base_tr=perfect)
    assert info["w"] == 0.0
    assert f == pytest.approx(bva["garch"].to_numpy())
    awful = btr.assign(garch=1e3)
    f, info = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0, base_va=bva, base_tr=awful)
    full = candidate.fit_predict(X_tr, y, rv, dates, X_va, candidate.merge(cfg, {"blend_with": None}), 0)[0]
    assert info["w"] == 1.0
    assert f == pytest.approx(full)
    grid = candidate.merge(cfg, {"blend_grid": candidate.CONFIG["blend_grid"]})
    assert candidate.fit_predict(X_tr, y, rv, dates, X_va, grid, 0, base_va=bva, base_tr=btr)[1]["w"] in candidate.CONFIG["blend_grid"]


@pytest.mark.parametrize("name", ["lgb", "gamma", "ridge", "har_vix", "resid_lgb", "mlp"])
def test_blend_with_full_weight_reproduces_each_model(toy, feats, name):
    plain, _, _, _ = run3(toy, feats, CASES[name])
    (f, info), _, _, _ = run3(toy, feats, CASES[name] | {"blend_with": "garch", "blend_grid": [1.0]})
    assert info["w"] == 1.0
    assert f == pytest.approx(plain[0], rel=1e-9)


def test_blend_after_avg_with(toy, feats):
    base = {"model": "har_vix", "extras.ticker_id": True, "avg_with": ["garch"]}
    plain, _, _, _ = run3(toy, feats, base)
    (f, info), _, _, _ = run3(toy, feats, base | {"blend_with": "ewma", "blend_grid": [1.0]})
    assert f == pytest.approx(plain[0]) and info["w"] == 1.0


def test_ledger_header_once_and_column_count(tmp_path):
    rv = load_runner()
    path = tmp_path / "sub" / "trials.tsv"
    row = {k: "x" for k in rv.LEDGER_COLS} | {"hypothesis": "a\tb\nc"}
    rv.append_ledger(path, row)
    rv.append_ledger(path, row)
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    assert lines[0].split("\t") == rv.LEDGER_COLS
    assert all(len(x.split("\t")) == 11 for x in lines)
    assert lines[1].split("\t")[1] == "a b c"


def test_table_has_footer_and_columns():
    rv = load_runner()
    rows = [{"fold": f, "n_rows": 10, "n_dates": 2} | {k: 0.5 for k in rv.STAT_KEYS} for f in ["2017", "pooled"]]
    md = rv.table_md(rows)
    lines = md.strip().splitlines()
    assert lines[0].count("|") == 13 and lines[-1] == rv.FOOTER
    assert len(lines) == 6


def test_keep_rule():
    rv = load_runner()
    inc = {"name": "t0", "pooled_qlike": 0.5, "fold_qlike": {"2017": 0.5, "2018": 0.5, "2019": 0.5}}

    def rows(qs):
        fr = [{"fold": y, "n_rows": 100, "qlike": q} for y, q in zip(["2017", "2018", "2019"], qs)]
        return fr + [{"fold": "pooled", "n_rows": 300, "qlike": sum(qs) / 3}]

    assert rv.keep(rows([0.49, 0.49, 0.49]), inc)
    assert not rv.keep(rows([0.4996, 0.4996, 0.4996]), inc)
    assert rv.keep(rows([0.51, 0.45, 0.45]), inc)
    assert not rv.keep(rows([0.51, 0.51, 0.40]), inc)
