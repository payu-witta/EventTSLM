import numpy as np
import pytest

from backbones.exaone import Exaone


@pytest.fixture(scope="module")
def model():
    return Exaone(device="cpu")


def walks(n=4, length=260, seed=0):
    rng = np.random.default_rng(seed)
    return (100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, length)), axis=1))).astype(np.float32)


def test_shape_and_levels(model):
    levels, q = model.predict(walks(), 20)
    assert q.shape == (4, 20, len(levels))
    assert q.dtype == np.float32
    assert 0.5 in levels
    assert np.all(np.diff(levels) > 0)


def test_finite_and_monotone(model):
    _, q = model.predict(walks(), 20)
    assert np.isfinite(q).all()
    assert (np.diff(q, axis=-1) >= 0).all()


def test_deterministic(model):
    ctx = walks()
    assert np.array_equal(model.predict(ctx, 20)[1], model.predict(ctx, 20)[1])


def test_batch_independent(model):
    ctx = walks()
    q = model.predict(ctx, 20)[1]
    for i in range(len(ctx)):
        assert np.allclose(q[i], model.predict(ctx[i:i + 1], 20)[1][0], rtol=1e-4)


def test_nan_context(model):
    ctx = walks()
    ctx[0, 100:130] = np.nan
    ctx[1, :80] = np.nan
    ctx[2, 3::7] = np.nan
    levels, q = model.predict(ctx, 20)
    assert np.isfinite(q).all()
    med = q[:, :, list(levels).index(0.5)]
    assert (np.abs(med / walks()[:, -1:] - 1) < 0.3).all()


def test_nan_is_masked_not_zero(model):
    full = walks(16)
    gap = full.copy()
    gap[:, :80] = np.nan
    i = list(model.levels).index(0.5)
    med = lambda c: model.predict(c, 20)[1][:, :, i]
    err_nan = np.abs(med(gap) - med(full)).mean()
    err_zero = np.abs(med(np.nan_to_num(gap, nan=0.0)) - med(full)).mean()
    assert err_nan < err_zero


def test_empty_and_inf_rows_do_not_leak(model):
    ctx = walks()
    clean = model.predict(ctx, 20)[1]
    bad = ctx.copy()
    bad[0] = np.nan
    bad[1, 50] = np.inf
    q = model.predict(bad, 20)[1]
    assert np.isnan(q[0]).all()
    assert np.isfinite(q[1:]).all()
    assert np.allclose(q[2:], clean[2:], rtol=1e-4)


def test_long_context_uses_recent_part(model):
    ctx = walks(length=700)
    assert np.array_equal(model.predict(ctx, 20)[1], model.predict(ctx[:, -512:], 20)[1])


def test_short_context(model):
    _, q = model.predict(walks(length=30), 20)
    assert q.shape[:2] == (4, 20)
    assert np.isfinite(q).all()


def test_constant_series(model):
    ctx = np.full((2, 260), 50.0, dtype=np.float32)
    _, q = model.predict(ctx, 20)
    assert np.allclose(q, 50.0, rtol=1e-2)
