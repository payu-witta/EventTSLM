import re

import numpy as np
import pandas as pd
import pytest

from volrisk import zoo


def test_contexts_end_on_the_origin_and_never_read_ahead():
    vals = np.arange(40, dtype=float).reshape(20, 2)
    a = zoo.build_contexts(vals, [10, 3], [1, 0], 6)
    vals2 = vals.copy()
    vals2[11:] = 999.0
    b = zoo.build_contexts(vals2, [10, 3], [1, 0], 6)
    np.testing.assert_array_equal(a, b)
    assert a[0, -1] == vals[10, 1] and a[0, 0] == vals[5, 1]
    assert np.isnan(a[1, :2]).all() and a[1, -1] == vals[3, 0]


def test_trim_drops_padding_but_keeps_gaps():
    x = np.array([np.nan, np.nan, 1.0, np.nan, 2.0], dtype=np.float32)
    np.testing.assert_array_equal(np.isnan(zoo.trim(x)), [False, True, False])
    assert len(zoo.trim(np.full(3, np.nan))) == 1


def test_sample_rows_only_picks_full_contexts_and_is_seeded():
    pos = np.arange(1000)
    r = zoo.sample_rows(pos, 512, 50, 0)
    assert (pos[r] >= 511).all() and len(set(r)) == 50 and (np.diff(r) > 0).all()
    np.testing.assert_array_equal(r, zoo.sample_rows(pos, 512, 50, 0))
    with pytest.raises(ValueError):
        zoo.sample_rows(pos, 512, 600, 0)
    mixed = zoo.sample_rows(pos, 512, 600, 0, full_only=False)
    assert (pos[mixed] < 511).any() and len(set(mixed)) == 600


def test_frame_layout_matches_what_run_vol_reads():
    q = np.sort(np.random.default_rng(0).normal(size=(3, 5, 9)), axis=-1)
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp("2019-01-02"), t) for t in "ABC"], names=["date", "ticker"])
    df = zoo.to_frame(q, idx)
    # candidate.tsfm_cols parses columns with this pattern and needs q0.1, q0.5 and q0.9 at every step
    parsed = [(float(m[1]), int(m[2])) for c in df.columns if (m := re.fullmatch(r"q([0-9.]+)_h([0-9]+)", c))]
    assert len(parsed) == 45 and {(lv, h) for lv in (0.1, 0.5, 0.9) for h in range(1, 6)} <= set(parsed)
    assert df.loc[(pd.Timestamp("2019-01-02"), "B"), "q0.5_h3"] == np.float32(q[1, 2, 4])
    with pytest.raises(ValueError):
        zoo.to_frame(q[:, :, :7], idx)


def test_check_flags_bad_forecasts():
    ctx = np.ones((2, 4), dtype=np.float32)
    good = np.sort(np.random.default_rng(1).normal(size=(2, 5, 9)), axis=-1)
    assert zoo.check(good, ctx) == []
    bad = good.copy()
    bad[0, 0, ::-1] = bad[0, 0].copy()
    bad[1, 2, 3] = np.nan
    assert len(zoo.check(bad, ctx)) == 2


def test_batch_invariance_catches_rows_that_share_information():
    ctxs = [np.full(5, float(i)) for i in range(4)]
    alone = lambda cs: np.stack([np.full((5, 9), c[-1]) for c in cs])
    mixed = lambda cs: np.stack([np.full((5, 9), c[-1] + np.mean([d[-1] for d in cs])) for c in cs])
    assert zoo.batch_invariant(alone, ctxs) == (0.0, True)
    assert not zoo.batch_invariant(mixed, ctxs)[1]
    nan_alone = lambda cs: np.stack([np.full((5, 9), np.nan if len(cs) == 1 else c[-1]) for c in cs])
    assert zoo.batch_invariant(nan_alone, ctxs) == (float("inf"), False)


def test_classical_har_is_causal_and_sorted():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tsfm_zoo"))
    import classical
    rng = np.random.default_rng(0)
    x = np.zeros(400)
    for t in range(1, 400):
        x[t] = 0.9 * x[t - 1] + rng.normal()
    q = classical.forecast_one(x)
    assert q.shape == (5, 9) and (np.diff(q, axis=1) >= 0).all()
    assert abs(q[0, 4] - 0.9 * x[-1]) < 0.6
    np.testing.assert_array_equal(q, classical.forecast_one(x.copy()))
    assert np.isnan(classical.forecast_one(x[:30])).all()
