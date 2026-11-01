import numpy as np
import pandas as pd
import pytest

from encoders.transforms import pool
from pipeline.data import sessions
from pipeline.earnings import aggregate, assign_splits, chunk_sequences, check_label_gaps, donor_candidates, draw_donors, is_earnings, price_windows, standardize
from pipeline.events import first_origin
from pipeline.filings import clean, earnings_exhibit

BOUNDS = {"train": ("2014-01-01", "2019-11-25"), "val": ("2020-01-02", "2021-11-26"), "test": ("2022-01-03", "2026-09-17")}


def et(s):
    return pd.Timestamp(s, tz="America/New_York").tz_convert("UTC")


def filings(rows):
    f = pd.DataFrame(rows, columns=["ticker", "available_at", "accession", "exhibit", "ntok", "sha"])
    f["available_at"] = pd.DatetimeIndex(f["available_at"]).as_unit("ns")
    f["origin"] = first_origin(f["available_at"])
    f["row"] = np.arange(len(f))
    return f


def test_is_earnings():
    ev = pd.DataFrame({"event_type": ["8-K", "8-K", "8-K/A", "8-K"], "items": ["2.02,9.01", "7.01,9.01", "2.02", "1.01,2.02"]})
    assert is_earnings(ev).tolist() == [True, False, False, True]
    ev = pd.DataFrame({"event_type": ["8-K", "8-K", "8-K"], "items": ["1.01, 2.02 ,9.01", None, "12.02"]})
    assert is_earnings(ev).tolist() == [True, False, False]


def test_after_close_and_half_day_roll_forward():
    f = filings([
        ("A", et("2024-11-29 12:59"), "a1", True, 10, "x"),
        ("B", et("2024-11-29 13:01"), "b1", True, 10, "y"),
        ("C", et("2024-11-27 16:00"), "c1", True, 10, "z"),
        ("D", et("2024-11-27 16:00:01"), "d1", True, 10, "w"),
        ("E", et("2024-11-30 09:00"), "e1", True, 10, "v")
    ])
    # half day closes at 13:00, a close exactly at availability still counts
    assert [str(pd.Timestamp(o).date()) for o in f["origin"]] == ["2024-11-29", "2024-12-02", "2024-11-27", "2024-11-29", "2024-12-02"]


def test_aggregate_one_example_per_pair():
    f = filings([
        ("A", et("2023-04-25 07:00"), "a1", True, 100, "x"),
        ("A", et("2023-04-25 16:00"), "a2", False, 50, "y"),
        ("A", et("2023-04-25 16:30"), "a3", True, 20, "z"),
        ("B", et("2023-04-25 08:00"), "b1", True, 70, "w")
    ])
    ex, groups = aggregate(f)
    assert list(ex["id"]) == ["A-2023-04-25", "A-2023-04-26", "B-2023-04-25"]
    a = ex.iloc[0]
    assert (a["n"], a["exhibit"], a["tokens"], a["accessions"]) == (2, 0.5, 150, "a1;a2")
    # latest filing is at the close itself, so zero minutes
    assert a["minutes"] == 0 and ex.iloc[2]["minutes"] == 8 * 60
    assert [sorted(g.tolist()) for g in groups] == [[0, 1], [2], [3]]
    x = np.eye(4, 3)[[0, 1, 2, 2]]
    z = pool(x, groups)
    assert np.allclose(z[0], [2 ** -0.5, 2 ** -0.5, 0]) and np.allclose(np.linalg.norm(z, axis=1), 1)


def docs(*ns, dim=3):
    return [np.full((n, dim), 10 * d + np.arange(1, n + 1)[:, None], np.float32) for d, n in enumerate(ns)]


def test_chunk_sequences_keep_document_order_and_pad():
    x, m, total = chunk_sequences(docs(2, 3, 1), [2, 3, 1], [[1, 0], [2]], 64)
    assert x.shape == (2, 64, 3) and m.shape == (2, 64) and x.dtype == np.float32 and m.dtype == bool
    assert x[0, :5, 0].tolist() == [11, 12, 13, 1, 2] and x[1, :1, 0].tolist() == [21]
    assert m.sum(axis=1).tolist() == [5, 1] and total.tolist() == [5, 1]
    assert (m == (np.arange(64) < m.sum(axis=1)[:, None])).all()
    assert not x[~m].any()


def test_chunk_sequences_cap():
    x, m, total = chunk_sequences(docs(3, 4), [3, 4], [[0, 1], [1]], 5)
    assert x.shape == (2, 5, 3) and total.tolist() == [7, 4]
    assert x[0, :, 0].tolist() == [1, 2, 3, 11, 12] and m[0].all()
    assert x[1, :, 0].tolist() == [11, 12, 13, 14, 0] and m[1].tolist() == [True] * 4 + [False]


def test_chunk_sequences_64_cap_with_documents_stored_at_the_cap():
    d = docs(64, 10)
    x, m, total = chunk_sequences(d, [70, 10], [[0, 1], [1, 0]], 64)
    assert total.tolist() == [80, 80] and m.all()
    assert x[0, -1, 0] == 64 and x[1, :10, 0].tolist() == list(range(11, 21)) and x[1, 10, 0] == 1
    with pytest.raises(ValueError):
        chunk_sequences(docs(60), [70], [[0]], 64)


def test_price_windows_need_full_history_without_fill():
    idx = sessions("2020-01-02", "2020-12-31")
    closes = pd.DataFrame({"A": np.linspace(10, 20, len(idx)), "B": np.linspace(5, 6, len(idx))}, index=idx)
    closes.iloc[100, 1] = np.nan
    o = [idx[8], idx[9], idx[50], idx[95], idx[-5]]
    ctx, tgt, ok = price_windows(closes, ["A", "A", "A", "B", "A"], o, 10, 5)
    assert ok.tolist() == [False, True, True, False, False]
    assert ctx[2, -1] == np.float32(closes["A"].iloc[50]) and tgt[2, 0] == np.float32(closes["A"].iloc[51])
    assert ctx.shape == (5, 10) and tgt.shape == (5, 5)


def test_splits_and_label_gaps():
    idx = sessions("2014-01-02", "2026-10-16")
    o = pd.DatetimeIndex(["2019-11-25", "2019-12-02", "2020-01-02", "2021-11-26", "2021-12-01", "2022-01-03", "2026-09-17", "2026-09-18"])
    s = assign_splits(o, BOUNDS)
    assert s.tolist() == ["train", "", "val", "val", "", "test", "test", ""]
    check_label_gaps(idx, o[s != ""], s[s != ""], BOUNDS, 20)
    with pytest.raises(ValueError):
        check_label_gaps(idx, o[s != ""], s[s != ""], BOUNDS, 25)


def test_donors_are_causal_and_from_other_companies():
    f = filings([
        ("A", et("2023-04-25 07:00"), "a1", True, 10, "x"),
        ("B", et("2023-04-25 08:00"), "b1", True, 10, "y"),
        ("C", et("2023-04-25 17:00"), "c1", True, 10, "z"),
        ("D", et("2023-01-10 08:00"), "d1", True, 10, "w"),
        ("E", et("2023-01-30 08:00"), "e1", True, 10, "v"),
        ("F", et("2023-04-25 09:00"), "f1", True, 10, "x")
    ])
    ex, _ = aggregate(f)
    ex["split"] = "test"
    ex.loc[ex["ticker"] == "B", "split"] = "val"
    c = donor_candidates(ex, 90)
    name = dict(zip(range(len(ex)), ex["ticker"]))
    got = {name[i]: sorted(name[j] for j in c[i]) for i in range(len(ex))}
    # A: B is another split, C is after the close, D is over 90 days back, F has identical text
    assert got["A"] == ["E"]
    assert got["C"] == ["A", "E", "F"]
    assert got["D"] == []
    d = draw_donors(c, 0)
    assert d[ex.index[ex.ticker == "D"][0]] == -1
    assert np.array_equal(d, draw_donors(c, 0))


def test_standardize_uses_train_rows_only():
    u = np.array([[1.0, 3.0], [3.0, 3.0], [100.0, 7.0]])
    z, st = standardize(u, np.array([0, 1]))
    assert np.allclose(z[:2, 0], [-1, 1]) and np.allclose(z[:2, 1], 0) and z[2, 1] == 4
    assert st["std"][1] == 1.0


def test_earnings_exhibit_choice():
    primary = "Item 2.02 Results of Operations and Financial Condition. Attached as Exhibit 99.1 is our release."
    assert earnings_exhibit([("8-K", "/a.htm"), ("EX-99", "/b.htm"), ("EX-99.1", "/c.htm")], primary) == ("EX-99.1", "/c.htm")
    assert earnings_exhibit([("8-K", "/a.htm"), ("EX-99", "/b.htm"), ("EX-99.2", "/c.htm")], primary) is None
    assert earnings_exhibit([("EX-99.1", "/c.htm")]) is None
    assert earnings_exhibit([("8-K", "/a.htm"), ("GRAPHIC", "/g.jpg")]) is None


def test_clean():
    assert clean("EX-99.1 2 ex991.htm Acme reports Q1 net loss of $(1.2) million, down 3%") == "Acme reports Q1 net loss of $(1.2) million, down 3%"
    body = "8-K 1 a8k.htm Cover page junk Item 2.02 Results of Operations. Revenue was $5 billion. SIGNATURES Pursuant to the requirements of the Securities Exchange Act of 1934, the registrant has duly caused this report to be signed on its behalf by the undersigned hereunto duly authorized. Acme By: /s/ J. Doe Attachment I Revenue grew 3% and guidance was raised."
    assert clean(body, primary=True) == "Item 2.02 Results of Operations. Revenue was $5 billion. Acme By: /s/ J. Doe Attachment I Revenue grew 3% and guidance was raised."
