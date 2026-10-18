import numpy as np
import pandas as pd
import pytest

from backbones.naive import Persistence
from pipeline.evaluate import at_levels, calendar_bootstrap, interval_stats, losses, paired_bootstrap, summarize


def fixture(n_tickers=12, n_origins=30, horizon=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_tickers * n_origins
    ctx = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 50)), axis=1))
    tgt = ctx[:, -1:] * np.exp(np.cumsum(rng.normal(0, 0.01, (n, horizon)), axis=1))
    origins = pd.bdate_range("2022-01-03", periods=n_origins).to_numpy()
    return {"context": ctx.astype(np.float32), "target": tgt.astype(np.float32), "ticker": np.tile([f"T{i}" for i in range(n_tickers)], n_origins).astype(object), "origin": np.repeat(origins, n_tickers)}


def oracle(w):
    levels = np.array([0.1, 0.5, 0.9])
    return levels, np.repeat(w["target"][:, :, None], 3, axis=2)


def test_persistence_matches_zero_change():
    w = fixture()
    levels, q = Persistence().predict(w["context"], 20)
    assert q.shape == (len(w["context"]), 20, 1)
    s = summarize(losses(w, levels, q, [5, 20]))
    assert np.allclose(s["mase_rel"], 1.0)
    assert s["hit_rate"].isna().all()
    assert s["ic"].isna().all()


def test_oracle_is_perfect():
    w = fixture()
    s = summarize(losses(w, *oracle(w), [5, 20]))
    assert np.allclose(s["mae_ret"], 0, atol=1e-6)
    assert np.allclose(s["hit_rate"], 1.0)
    assert np.allclose(s["ic"], 1.0)
    assert np.allclose(s["pinball"], 0, atol=1e-6)
    assert (s["n"] == 360).all() and (s["origins"] == 30).all()


def test_at_levels_interpolates():
    q = np.array([[1.0, 5.0, 9.0]])
    out = at_levels(q, np.array([0.1, 0.5, 0.9]), np.array([0.1, 0.3, 0.5, 0.95]))
    assert np.allclose(out[0, :3], [1, 3, 5])
    assert np.isnan(out[0, 3])


def test_missing_median_raises():
    w = fixture()
    with pytest.raises(AssertionError):
        losses(w, np.array([0.1, 0.9]), np.zeros((len(w["context"]), 20, 2)), [5])


def test_paired_bootstrap():
    w = fixture()
    a = losses(w, *Persistence().predict(w["context"], 20), [20])
    b = losses(w, *oracle(w), [20])
    same = paired_bootstrap(a, a, "abs_err", block=4)
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0
    worse = paired_bootstrap(a, b, "abs_err", block=4)
    assert worse["diff"] > 0 and worse["lo"] > 0
    with pytest.raises(AssertionError):
        paired_bootstrap(a, b.iloc[:-1], "abs_err", block=4)


def events(t=60, n=40, seed=1):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2022-01-03", periods=t)
    return rng.normal(0.1, 1.0, n), sessions[rng.integers(0, t, n)], sessions


def test_calendar_identical_models():
    _, dates, sessions = events()
    r = calendar_bootstrap(np.zeros(40), dates, sessions, block=5)
    assert r["diff"] == 0 and r["se"] == 0
    assert all(r[k] == 0 for k in ["lo_0.9500", "hi_0.9500", "lo_0.9833", "hi_0.9833"])


def test_calendar_constant():
    _, dates, sessions = events()
    r = calendar_bootstrap(np.full(40, 0.25), dates, sessions, block=5)
    for k in ["diff", "lo_0.9500", "hi_0.9500", "lo_0.9833", "hi_0.9833"]:
        assert r[k] == pytest.approx(0.25)


def test_calendar_worse_everywhere():
    _, dates, sessions = events()
    d = np.random.default_rng(2).uniform(0.5, 1.5, 40)
    r = calendar_bootstrap(d, dates, sessions, block=5)
    assert r["diff"] > 0 and r["lo_0.9500"] > 0 and r["lo_0.9833"] > 0


def test_calendar_levels_nest():
    d, dates, sessions = events()
    r = calendar_bootstrap(d, dates, sessions, block=5)
    assert r["lo_0.9833"] <= r["lo_0.9500"] < r["hi_0.9500"] <= r["hi_0.9833"]
    assert r["lo_0.9500"] < r["diff"] < r["hi_0.9500"]


def test_calendar_unknown_date_raises():
    d, dates, sessions = events()
    dates = dates.to_numpy().copy()
    dates[3] = np.datetime64("2022-01-08")
    with pytest.raises(ValueError):
        calendar_bootstrap(d, dates, sessions, block=5)


def test_calendar_empty_sessions_change_interval_not_diff():
    d, dates, sessions = events()
    more = pd.bdate_range("2022-01-03", periods=120)
    a = calendar_bootstrap(d, dates, sessions, block=5)
    b = calendar_bootstrap(d, dates, more, block=5)
    assert a["diff"] == b["diff"]
    assert (a["sessions"], b["sessions"]) == (60, 120)
    assert (a["lo_0.9500"], a["hi_0.9500"]) != (b["lo_0.9500"], b["hi_0.9500"])


def test_calendar_reproducible():
    d, dates, sessions = events()
    a = calendar_bootstrap(d, dates, sessions, block=5, seed=3)
    assert a == calendar_bootstrap(d, dates.to_numpy(), sessions, block=5, seed=3)
    assert a["lo_0.9500"] != calendar_bootstrap(d, dates, sessions, block=5, seed=4)["lo_0.9500"]


def test_calendar_tiny_identity():
    sessions = pd.bdate_range("2022-01-03", periods=4)
    dates = sessions[[0, 0, 2, 3]]
    r = calendar_bootstrap([1.0, 3.0, 5.0, 7.0], dates, sessions, block=4, n=50)
    assert r["diff"] == 4.0 and r["se"] == 0
    assert r["lo_0.9500"] == 4.0 and r["hi_0.9833"] == 4.0
    assert (r["events"], r["sessions"], r["block"], r["resamples"], r["dropped"]) == (4, 4, 4, 50, 0)


def test_calendar_weights_by_event_count():
    sessions = pd.bdate_range("2022-01-03", periods=2)
    dates = sessions[[0, 0, 0, 1]]
    r = calendar_bootstrap([1.0, 1.0, 1.0, 5.0], dates, sessions, block=1, levels=(0.4,))
    assert r["diff"] == 2.0
    # stat is 1, 2 (mixed draw, 8/4) or 5 w.p. 1/4, 1/2, 1/4. session means would give 3 for the mixed draw
    assert r["lo_0.4000"] == 2.0 and r["hi_0.4000"] == 2.0


def test_calendar_drops_empty_resamples():
    sessions = pd.bdate_range("2022-01-03", periods=2)
    r = calendar_bootstrap([2.0], sessions[[0]], sessions, block=1, n=2000)
    assert r["resamples"] + r["dropped"] == 2000
    assert 400 < r["dropped"] < 600
    assert r["lo_0.9500"] == 2.0 and r["hi_0.9500"] == 2.0


def spread(w):
    levels = np.array([0.1, 0.5, 0.9])
    return levels, w["target"][:, :, None] * np.array([0.95, 1.0, 1.05])


def test_interval_stats_oracle():
    w = fixture(n_tickers=4, n_origins=5)
    s = interval_stats(w, *oracle(w), [5, 20])
    assert s.shape[0] == 2 * 20
    assert (s["cover"] == 1).all()
    assert np.allclose(s["width"], 0)
    assert (s["crossed"] == 0).all()


def test_interval_stats_shape_and_columns():
    w = fixture(n_tickers=4, n_origins=5)
    s = interval_stats(w, *spread(w), [1, 5, 20])
    assert list(s.columns) == ["ticker", "origin", "h", "cover", "width", "crossed"]
    assert len(s) == 20 * 3
    assert (s["h"].to_numpy().reshape(3, 20) == [[1], [5], [20]]).all()
    assert (s["width"] > 0).all()


def test_interval_stats_crossed_uses_raw_but_sorted_endpoints():
    w = fixture(n_tickers=4, n_origins=5)
    levels, q = spread(w)
    base = interval_stats(w, levels, q, [5, 20])
    bad = q.copy()
    bad[7, 4] = bad[7, 4, ::-1]
    s = interval_stats(w, levels, bad, [5, 20])
    assert s["crossed"].sum() == 1 and s["crossed"].iloc[7] == 1
    assert s["cover"].iloc[7] == 1
    assert np.allclose(s["cover"], base["cover"]) and np.allclose(s["width"], base["width"])


def test_interval_stats_uncovered_levels_are_nan():
    w = fixture(n_tickers=4, n_origins=5)
    s = interval_stats(w, np.array([0.5]), w["target"][:, :, None], [5])
    assert s["cover"].isna().all() and s["width"].isna().all()
    assert (s["crossed"] == 0).all()
