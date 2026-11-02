import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from pipeline.data import sessions
from volrisk import candidate, harness

NAMES = ["lrv1", "lrv5", "lrv22", "lrv66", "lrv252", "labs5", "labs22", "lpk1", "lpk5", "lpk22", "lgk5", "lgk22", "lrs5", "lrs22", "lgap5", "lgap22", "gap_share22", "r1", "r5", "r22", "lvol1_22", "lvol5_22", "mkt_r1", "mkt_lrv5", "mkt_lrv22", "disp1", "disp5", "beta252", "lidio252", "lvix", "dlvix5", "vrp22", "spx_lrv5", "spx_lrv22", "spx_lpk5", "dow", "month", "span_days", "since_er"]
COLS = ["AAA", "BBB", "CCC"]
CHEAP = candidate.CONFIG | {"params": candidate.CONFIG["params"] | {"min_data_in_leaf": 20}, "rounds": 30, "early_stop": 5}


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


def load_runner():
    spec = importlib.util.spec_from_file_location("run_vol", Path(__file__).resolve().parents[1] / "scripts" / "run_vol.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_features_align_and_names(toy, events):
    wide, ext, panel = toy
    X = candidate.features(wide, ext, panel, events)
    assert X.index.equals(panel.index)
    assert list(X.columns) == NAMES == candidate.CONFIG["features"]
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


def test_fit_predict_positive_and_finite(toy, events):
    wide, ext, panel = toy
    X = candidate.features(wide, ext, panel, events)
    idx = wide["aclose"].index
    dates = panel.index.get_level_values("date")
    tr = np.asarray(dates <= idx[690])
    va = np.asarray(dates >= idx[700])
    n = len(candidate.best_iters)
    f = candidate.fit_predict(X[tr], panel["y"].to_numpy()[tr], panel["rv_fwd"].to_numpy()[tr], dates[tr], X[va], CHEAP, 0)
    assert f.shape == (va.sum(),)
    assert np.isfinite(f).all() and (f > 0).all()
    assert len(candidate.best_iters) == n + 1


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
