import numpy as np
import pandas as pd
import pytest

from fusion.covariates import daily_features, past_covariates
from pipeline.events import cal, check_causal, delay_events, first_origin, load_events, mismatch_tickers, shuffle_within_session


def at(*s, tz="America/New_York"):
    return pd.DatetimeIndex([pd.Timestamp(x, tz=tz) for x in s]).tz_convert("UTC").as_unit("ns")


def make_events(rows):
    df = pd.DataFrame(rows, columns=["ticker", "t"])
    df["available_at"] = at(*df.pop("t"))
    df["event_id"] = [f"e{i}" for i in range(len(df))]
    df["origin"] = first_origin(df["available_at"])
    return df


@pytest.mark.parametrize("t, want", [
    ("2023-03-15 15:59:59", "2023-03-15"),
    ("2023-03-15 16:00:00", "2023-03-15"),
    ("2023-03-15 16:00:01", "2023-03-16"),
    ("2023-03-15 02:00:00", "2023-03-15"),
    ("2023-11-24 12:59:59", "2023-11-24"),
    ("2023-11-24 13:00:00", "2023-11-24"),
    ("2023-11-24 13:00:01", "2023-11-27"),
    ("2023-11-24 13:30:00", "2023-11-27"),
    ("2023-03-18 10:00:00", "2023-03-20"),
    ("2023-03-19 23:00:00", "2023-03-20"),
    ("2023-07-04 12:00:00", "2023-07-05"),
    ("2023-04-07 10:00:00", "2023-04-10"),
    ("2023-12-29 17:00:00", "2024-01-02")
])
def test_first_origin_eastern(t, want):
    assert first_origin(at(t))[0] == np.datetime64(want, "ns")


@pytest.mark.parametrize("t, want", [
    ("2023-03-10 20:59:59", "2023-03-10"),
    ("2023-03-10 21:00:00", "2023-03-10"),
    ("2023-03-10 21:00:01", "2023-03-13"),
    ("2023-03-13 19:59:59", "2023-03-13"),
    ("2023-03-13 20:00:00", "2023-03-13"),
    ("2023-03-13 20:00:01", "2023-03-14"),
    ("2023-11-02 20:00:00", "2023-11-02"),
    ("2023-11-02 20:00:01", "2023-11-03"),
    ("2023-11-06 21:00:00", "2023-11-06"),
    ("2023-11-06 21:00:01", "2023-11-07")
])
def test_first_origin_dst_from_utc(t, want):
    assert first_origin(at(t, tz="UTC"))[0] == np.datetime64(want, "ns")


def test_load_events_dedupes_and_drops_other_tickers(tmp_path):
    df = pd.DataFrame({
        "ticker": ["MSFT", "AAPL", "AAPL", "ZZZZ"],
        "available_at": pd.to_datetime(["2023-03-14 15:00", "2023-03-14 14:00", "2023-03-14 14:00", "2023-03-14 13:00"], utc=True),
        "event_id": ["b", "a", "a", "c"],
        "text": ["x", "y", "y", "z"]
    })
    df.to_parquet(tmp_path / "e.parquet")
    out = load_events(tmp_path / "e.parquet", ["AAPL", "MSFT"])
    assert out["event_id"].tolist() == ["a", "b"]
    assert str(out["available_at"].dtype) == "datetime64[ns, UTC]"
    assert out["origin"].tolist() == [pd.Timestamp("2023-03-14")] * 2


def test_load_events_rejects_naive_times(tmp_path):
    pd.DataFrame({"ticker": ["AAPL"], "available_at": pd.to_datetime(["2023-03-14 15:00"]), "event_id": ["a"]}).to_parquet(tmp_path / "e.parquet")
    with pytest.raises(ValueError):
        load_events(tmp_path / "e.parquet")


def fixture_sessions():
    return pd.DatetimeIndex(cal.sessions_in_range("2023-03-06", "2023-03-31")).as_unit("ns")


def test_daily_features_mean_count_and_zeros():
    ev = make_events([
        ("AAA", "2023-03-14 10:00:00"),
        ("AAA", "2023-03-14 15:00:00"),
        ("AAA", "2023-03-14 17:00:00"),
        ("BBB", "2023-03-17 18:00:00"),
        ("CCC", "2023-03-16 16:00:00")
    ])
    x = np.array([[1, 2], [3, 4], [10, 10], [5, 6], [7, 8]])
    s = fixture_sessions()
    d = daily_features(ev, x, s, ["AAA", "BBB", "CCC"])
    assert d.shape == (len(s), 3, 3) and d.dtype == np.float32
    assert d[s.get_loc(pd.Timestamp("2023-03-14")), 0].tolist() == [2, 3, 2]
    assert d[s.get_loc(pd.Timestamp("2023-03-15")), 0].tolist() == [10, 10, 1]
    assert d[s.get_loc(pd.Timestamp("2023-03-16")), 2].tolist() == [7, 8, 1]
    assert d[s.get_loc(pd.Timestamp("2023-03-20")), 1].tolist() == [5, 6, 1]
    assert d[:, :, -1].sum() == 5
    assert (d[:, :, -1] == 0).sum() == d.shape[0] * 3 - 4


def test_past_covariates_columns_line_up_with_context():
    s = fixture_sessions()
    daily = np.arange(len(s) * 2 * 3, dtype=np.float32).reshape(len(s), 2, 3)
    w = {"ticker": np.array(["BBB", "AAA", "AAA"], dtype=object), "origin": s.values[[10, 2, 0]]}
    L = 5
    out = past_covariates(daily, s, ["AAA", "BBB"], w, L)
    assert out.shape == (3, 3, L)
    for n, (t, o) in enumerate([(1, 10), (0, 2), (0, 0)]):
        for j in range(L):
            r = o - (L - 1) + j
            want = daily[r, t] if r >= 0 else np.zeros(3)
            assert np.array_equal(out[n, :, j], want)
    assert np.array_equal(out[:, :, -1], daily[[10, 2, 0], [1, 0, 0]])


def test_past_covariates_rejects_unknown_origin():
    s = fixture_sessions()
    w = {"ticker": np.array(["AAA"], dtype=object), "origin": np.array(["2023-03-18"], "datetime64[ns]")}
    with pytest.raises(ValueError):
        past_covariates(np.zeros((len(s), 1, 2), np.float32), s, ["AAA"], w, 3)


def random_events(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2023-03-01", tz="America/New_York") + pd.to_timedelta(rng.integers(0, 40 * 86400, n), unit="s")
    return make_events(list(zip(rng.choice(["AAA", "BBB", "CCC"], n), t.strftime("%Y-%m-%d %H:%M:%S")))), rng


def test_covariate_columns_only_hold_events_available_by_that_close():
    ev, _ = random_events()
    s = pd.DatetimeIndex(cal.sessions_in_range("2023-03-01", "2023-04-14")).as_unit("ns")
    tickers = ["AAA", "BBB", "CCC"]
    d = daily_features(ev, np.ones((len(ev), 1)), s, tickers)
    o, t = np.meshgrid(np.arange(len(s)), np.arange(3), indexing="ij")
    w = {"ticker": np.array(tickers, dtype=object)[t.ravel()], "origin": s.values[o.ravel()]}
    L = 7
    cov = past_covariates(d, s, tickers, w, L)
    closes = cal.closes
    for n in range(len(w["ticker"])):
        for j in range(L):
            r = o.ravel()[n] - (L - 1) + j
            if r < 0:
                assert cov[n, -1, j] == 0
                continue
            lo = closes.iloc[closes.index.get_loc(s[r]) - 1]
            hi = closes.loc[s[r]]
            inside = (ev["ticker"] == w["ticker"][n]) & (ev["available_at"] > lo) & (ev["available_at"] <= hi)
            assert cov[n, -1, j] == inside.sum()
    assert d[:, :, -1].sum() == (ev["origin"] <= s[-1]).sum()


def test_check_causal_passes_on_assigned_origins_and_raises_on_leak():
    ev, _ = random_events()
    check_causal(ev)
    i = cal.closes.index.get_indexer(pd.DatetimeIndex(ev["origin"]))
    leaky = ev.assign(origin=cal.closes.index.values[i - 1])
    with pytest.raises(ValueError):
        check_causal(leaky)
    s = pd.DatetimeIndex(cal.sessions_in_range("2023-03-01", "2023-04-14")).as_unit("ns")
    with pytest.raises(ValueError):
        daily_features(leaky, np.ones((len(ev), 1)), s, ["AAA", "BBB", "CCC"])


def test_shuffle_keeps_per_session_counts_and_times():
    ev, rng = random_events()
    sh = shuffle_within_session(ev, rng)
    assert sh.groupby("origin").size().equals(ev.groupby("origin").size())
    for o, g in ev.groupby("origin"):
        assert sorted(g["ticker"]) == sorted(sh.loc[sh["origin"] == o, "ticker"])
    assert sh["available_at"].equals(ev["available_at"])
    assert (sh["ticker"] != ev["ticker"]).any()
    check_causal(sh)


def test_mismatch_maps_each_ticker_to_one_other_ticker():
    ev, rng = random_events()
    tickers = ["AAA", "BBB", "CCC"]
    mm = mismatch_tickers(ev, tickers, rng)
    pairs = pd.DataFrame({"old": ev["ticker"], "new": mm["ticker"]}).drop_duplicates()
    assert len(pairs) == 3
    assert (pairs["old"] != pairs["new"]).all()
    assert sorted(pairs["new"]) == tickers
    assert mm["available_at"].equals(ev["available_at"])
    with pytest.raises(ValueError):
        mismatch_tickers(ev, ["AAA"], rng)


@pytest.mark.parametrize("k", [1, 3, 10])
def test_delay_only_moves_events_later_and_stays_causal(k):
    ev, _ = random_events()
    late = delay_events(ev, k)
    assert (late["available_at"] > ev["available_at"]).all()
    assert (late["origin"] > ev["origin"]).all()
    i = cal.closes.index.get_indexer(pd.DatetimeIndex(ev["origin"]))
    assert (late["origin"].values == cal.closes.index.values[i + k]).all()
    assert late.index.equals(ev.index)
    check_causal(late)
    lead = cal.closes.loc[ev["origin"]].values - ev["available_at"].values
    lead_late = cal.closes.loc[late["origin"]].values - late["available_at"].values
    assert (lead == lead_late).all()


def test_delay_zero_is_identity_and_negative_is_refused():
    ev, _ = random_events()
    pd.testing.assert_frame_equal(delay_events(ev, 0), ev)
    with pytest.raises(ValueError):
        delay_events(ev, -1)
