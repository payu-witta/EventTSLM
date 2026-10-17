import numpy as np
import pandas as pd
import pytest
from pipeline.data import sessions, load_closes, origins, make_windows, split_origins

L = 20
H = 5
OFF = {"AAA": 1000, "MMM": 2000, "ZZZ": 3000}


@pytest.fixture
def closes():
    idx = sessions("2020-06-01", "2021-12-31")
    base = np.arange(len(idx), dtype=float)
    return pd.DataFrame({t: o + base for t, o in [("ZZZ", 3000), ("AAA", 1000), ("MMM", 2000)]}, index=idx)


def decode(w, key):
    off = np.array([OFF[t] for t in w["ticker"]])[:, None]
    return (w[key] - off).astype(int)


def origin_pos(closes, w):
    return closes.index.get_indexer(pd.DatetimeIndex(w["origin"]))


def test_sessions_skip_weekends_and_holidays():
    s = sessions("2020-11-20", "2020-11-30")
    assert s.name == "date" and s.tz is None
    assert list(s.strftime("%Y-%m-%d")) == ["2020-11-20", "2020-11-23", "2020-11-24", "2020-11-25", "2020-11-27", "2020-11-30"]
    s = sessions("2021-07-01", "2021-07-09")
    assert list(s.strftime("%Y-%m-%d")) == ["2021-07-01", "2021-07-02", "2021-07-06", "2021-07-07", "2021-07-08", "2021-07-09"]
    assert (sessions("2019-01-01", "2023-12-31").dayofweek < 5).all()


def test_shapes_dtypes_and_order(closes):
    o = origins(closes, "2020-09-01", "2021-10-01", 5)
    w = make_windows(closes, o, L, H)
    n = len(o) * 3
    assert w["context"].shape == (n, L) and w["context"].dtype == np.float32
    assert w["target"].shape == (n, H) and w["target"].dtype == np.float32
    assert w["ticker"].shape == (n,) and w["ticker"].dtype == object
    assert w["origin"].shape == (n,) and w["origin"].dtype == np.dtype("datetime64[ns]")
    keys = list(zip(w["origin"], w["ticker"]))
    assert keys == sorted(keys)
    assert set(w["ticker"]) == {"AAA", "MMM", "ZZZ"}


def test_context_target_alignment(closes):
    o = origins(closes, "2020-09-01", "2021-10-01", 3)
    w = make_windows(closes, o, L, H)
    p = origin_pos(closes, w)
    cp = decode(w, "context")
    tp = decode(w, "target")
    exp_last = np.array([closes.at[d, t] for d, t in zip(w["origin"], w["ticker"])])
    np.testing.assert_array_equal(w["context"][:, -1], exp_last)
    np.testing.assert_array_equal(cp[:, -1], p)
    np.testing.assert_array_equal(tp[:, 0], p + 1)
    np.testing.assert_array_equal(cp, p[:, None] + np.arange(-L + 1, 1))
    np.testing.assert_array_equal(tp, p[:, None] + np.arange(1, H + 1))
    assert (cp.max(axis=1) < tp.min(axis=1)).all()


def test_first_target_skips_holiday(closes):
    w = make_windows(closes, pd.DatetimeIndex(["2020-11-25"]), L, H)
    assert w["target"][0, 0] == closes.at[pd.Timestamp("2020-11-27"), w["ticker"][0]]
    w = make_windows(closes, pd.DatetimeIndex(["2021-07-02"]), L, H)
    assert w["target"][0, 0] == closes.at[pd.Timestamp("2021-07-06"), w["ticker"][0]]


def test_drop_when_origin_close_is_nan(closes):
    d = closes.index[100]
    closes.loc[d, "AAA"] = np.nan
    w = make_windows(closes, pd.DatetimeIndex([d]), L, H)
    assert sorted(w["ticker"]) == ["MMM", "ZZZ"]


def test_drop_when_any_target_is_nan(closes):
    p = 100
    closes.iloc[p + 3, closes.columns.get_loc("MMM")] = np.nan
    o = closes.index[[p - 3, p - 2, p, p + 2, p + 3, p + 4]]
    w = make_windows(closes, o, L, H)
    dropped = {d for d in o if not ((w["origin"] == d.to_datetime64()) & (w["ticker"] == "MMM")).any()}
    # targets of origins p-2..p+2 contain position p+3; p+3 itself has a nan origin close
    assert dropped == set(closes.index[[p - 2, p, p + 2, p + 3]])
    assert (w["ticker"] == "AAA").sum() == len(o)


def test_context_nan_threshold_and_no_fill(closes):
    p = 100
    closes.iloc[p - 5, closes.columns.get_loc("AAA")] = np.nan
    closes.iloc[[p - 5, p - 6, p - 7], closes.columns.get_loc("MMM")] = np.nan
    d = closes.index[[p]]
    w = make_windows(closes, d, L, H)
    assert sorted(w["ticker"]) == ["AAA", "ZZZ"]
    row = list(w["ticker"]).index("AAA")
    assert np.isnan(w["context"][row]).sum() == 1
    assert np.isnan(w["context"][row, L - 1 - 5])
    w = make_windows(closes, d, L, H, max_nan=0)
    assert list(w["ticker"]) == ["ZZZ"]
    w = make_windows(closes, d, L, H, max_nan=0.2)
    assert sorted(w["ticker"]) == ["AAA", "MMM", "ZZZ"]


def test_short_history_and_missing_future_are_dropped(closes):
    n = len(closes)
    o = closes.index[[0, 5, L - 4, L - 1, n - H - 1, n - H, n - 1]]
    w = make_windows(closes, o, L, H)
    assert set(w["origin"]) == {closes.index[L - 1].to_datetime64(), closes.index[n - H - 1].to_datetime64()}


def test_origins_must_be_sessions(closes):
    with pytest.raises(ValueError):
        make_windows(closes, pd.DatetimeIndex(["2020-11-28"]), L, H)


def test_origins_stride_and_sessions(closes):
    o = origins(closes, "2020-11-21", "2021-03-31", 5)
    assert o[0] == pd.Timestamp("2020-11-23")
    assert o.isin(closes.index).all()
    assert o.max() <= pd.Timestamp("2021-03-31")
    assert (np.diff(closes.index.get_indexer(o)) == 5).all()
    assert pd.Timestamp("2020-11-26") not in o
    assert len(origins(closes, "2020-11-23", "2020-11-30", 1)) == 5


@pytest.mark.parametrize("stride", [1, 5])
@pytest.mark.parametrize("h", [5, 20])
def test_split_embargo(closes, stride, h):
    o = origins(closes, "2020-07-01", "2021-12-31", stride)
    vs, ts = "2021-03-01", "2021-08-02"
    s = split_origins(closes, o, h, vs, ts)
    idx = closes.index
    tr, va, te = s["train"], s["val"], s["test"]
    assert len(tr) and len(va) and len(te)
    assert tr.max() < pd.Timestamp(vs) <= va.min()
    assert va.max() < pd.Timestamp(ts) <= te.min()
    assert idx[idx.get_indexer(tr).max() + h] < va.min()
    assert idx[idx.get_indexer(va).max() + h] < te.min()
    assert idx.get_indexer(va).min() - idx.get_indexer(tr).max() > h
    assert idx.get_indexer(te).min() - idx.get_indexer(va).max() > h
    assert len(tr) + len(va) + len(te) <= len(o)
    assert not (set(tr) & set(va)) and not (set(va) & set(te))
    naive = o[o < pd.Timestamp(vs)][-1]
    assert idx[idx.get_indexer([naive])[0] + h] >= pd.Timestamp(vs)


def test_load_closes_reindexes_to_sessions(closes, tmp_path):
    df = closes.drop(pd.Timestamp("2020-07-15"))
    df.loc[pd.Timestamp("2020-07-18")] = 1.0
    df = df.sort_index()
    f = tmp_path / "c.parquet"
    df.to_parquet(f)
    out = load_closes(f)
    assert out.index.equals(closes.index) and out.index.name == "date"
    assert (out.dtypes == np.float64).all()
    assert out.loc["2020-07-15"].isna().all()
    assert out.drop(pd.Timestamp("2020-07-15")).equals(closes.drop(pd.Timestamp("2020-07-15")))
