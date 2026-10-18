import numpy as np
import pytest
from backbones.timestral import Timestral

L = 260
H = 20


@pytest.fixture(scope="module")
def model():
    return Timestral()


def prices(n, length=L, seed=0):
    rng = np.random.default_rng(seed)
    return (100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, length)), axis=1))).astype(np.float32)


def walks(n, k, length=L, seed=1):
    return np.random.default_rng(seed).normal(0, 1, (n, k, length)).cumsum(-1).astype(np.float32)


def test_shapes_levels_finite_monotone(model):
    ctx = prices(3)
    levels, q = model.predict(ctx, H)
    assert levels.shape == (21,) and 0.5 in levels
    assert np.all(np.diff(levels) > 0)
    assert q.shape == (3, H, 21) and q.dtype == np.float32
    assert np.isfinite(q).all()
    assert (np.diff(q, axis=-1) >= 0).all()
    mid = q[:, :, list(levels).index(0.5)]
    assert np.abs(mid[:, 0] - ctx[:, -1]).max() < 0.1 * ctx[:, -1].min()


def test_deterministic(model):
    ctx = prices(4)
    cov = walks(4, 2)
    assert np.array_equal(model.predict(ctx, H)[1], model.predict(ctx, H)[1])
    assert np.array_equal(model.predict(ctx, H, past_covariates=cov)[1], model.predict(ctx, H, past_covariates=cov)[1])


def test_internal_batching_matches_small_calls(model):
    ctx = prices(40)
    cov = walks(40, 8)
    _, full = model.predict(ctx, H, past_covariates=cov)
    parts = [model.predict(ctx[i:i + 10], H, past_covariates=cov[i:i + 10])[1] for i in range(0, 40, 10)]
    assert full.shape == (40, H, 21)
    assert np.allclose(full, np.concatenate(parts), atol=1e-3, rtol=0)


def test_nan_handling(model):
    ctx = prices(4)
    _, base = model.predict(ctx, H)
    bad = ctx.copy()
    bad[0, 100:105] = np.nan
    bad[1, :50] = np.nan
    bad[2, -1] = np.nan
    _, q = model.predict(bad, H)
    assert np.isfinite(q).all()
    assert np.array_equal(q[3], base[3])
    assert not np.array_equal(q[0], base[0])

    bad = ctx.copy()
    bad[0] = np.nan
    _, q = model.predict(bad, H)
    assert np.isnan(q[0]).all()
    assert np.isfinite(q[1:]).all()
    assert np.allclose(q[1:], base[1:], atol=1e-3, rtol=0)

    cov = walks(4, 2)
    cov[:, 0, 50:80] = np.nan
    cov[:, 1, -5:] = np.nan
    _, q = model.predict(ctx, H, past_covariates=cov)
    assert np.isfinite(q).all()


def test_covariate_shape_validation(model):
    ctx = prices(4)
    cov = walks(4, 2)
    with pytest.raises(ValueError):
        model.predict(ctx, H, past_covariates=cov[:3])
    with pytest.raises(ValueError):
        model.predict(ctx, H, past_covariates=cov[:, :, 1:])
    with pytest.raises(ValueError):
        model.predict(ctx, H, past_covariates=cov[:, 0])
    levels, q = model.predict(ctx, H, past_covariates=cov)
    assert q.shape == (4, H, len(levels)) and q.dtype == np.float32
    assert (np.diff(q, axis=-1) >= 0).all()


def test_covariates_change_output(model):
    ctx = prices(4)
    _, base = model.predict(ctx, H)
    _, q = model.predict(ctx, H, past_covariates=walks(4, 2))
    assert np.abs(q - base).max() > 1e-2

    _, z = model.predict(ctx, H, past_covariates=np.zeros((4, 1, L), dtype=np.float32))
    width = (base[:, :, -2] - base[:, :, 1]).mean()
    assert np.abs(z - base).mean() < 0.05 * width


def test_lagged_covariate_helps(model):
    n, k = 64, 5
    rng = np.random.default_rng(7)
    c = 50 + rng.normal(0, 1, (n, L + H)).cumsum(-1) * rng.uniform(0.5, 2, (n, 1))
    y = np.full_like(c, np.nan)
    y[:, k:] = c[:, :-k] + rng.normal(0, 0.05, (n, L + H - k))
    ctx = y[:, :L].astype(np.float32)
    tgt = y[:, L:]
    levels, q0 = model.predict(ctx, H)
    _, q1 = model.predict(ctx, H, past_covariates=c[:, None, :L].astype(np.float32))
    mid = list(levels).index(0.5)
    err0 = np.abs(q0[:, :k, mid] - tgt[:, :k]).mean()
    err1 = np.abs(q1[:, :k, mid] - tgt[:, :k]).mean()
    assert err1 < 0.9 * err0

    rn = (50 + walks(n, 1, seed=99)).astype(np.float32)
    _, q2 = model.predict(ctx, H, past_covariates=rn)
    assert np.abs(q2[:, :k, mid] - tgt[:, :k]).mean() > err1


def test_long_context_keeps_recent_part(model):
    n = 32768
    ctx = prices(2, n + 100)
    cov = walks(2, 1, n + 100)
    _, q = model.predict(ctx, H, past_covariates=cov)
    _, cut = model.predict(ctx[:, -n:], H, past_covariates=cov[:, :, -n:])
    assert np.array_equal(q, cut)
