"""Shared pieces for caching forecasts from many time-series foundation models in one comparable format.

Every model gets the same contexts (built here, once) and must return the same nine decile levels, so the
features `candidate.tsfm_features` derives from a cache mean the same thing whichever model wrote it.
Only numpy and pandas are imported, so a model's own environment can use this file too.
"""
import numpy as np
import pandas as pd

HORIZON = 5
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def build_contexts(vals, pos, col, n):
    """Row i's context is vals[pos[i]-n+1 .. pos[i], col[i]]: it ends on the origin day and never reads past it.

    Returns an (rows, n) float32 array, left-padded with NaN where the history is shorter than n.
    """
    out = np.full((len(pos), n), np.nan, dtype=np.float32)
    for i, (p, c) in enumerate(zip(pos, col)):
        x = vals[max(0, p - n + 1):p + 1, c].astype(np.float32)
        x[~np.isfinite(x)] = np.nan
        out[i, n - len(x):] = x
    return out


def trim(ctx):
    """Drop the left NaN padding, keeping interior gaps as NaN, so each model sees only real history."""
    real = np.flatnonzero(np.isfinite(ctx))
    return ctx[real[0]:] if len(real) else ctx[-1:]


def sample_rows(pos, n_ctx, k, seed, full_only=True):
    """k rows chosen at random, sorted, for smoke tests and speed estimates.

    full_only keeps rows with a full n_ctx-day context; otherwise any row, so short histories get tested too.
    """
    full = np.flatnonzero(np.asarray(pos) >= n_ctx - 1) if full_only else np.arange(len(pos))
    if len(full) < k:
        raise ValueError(f"only {len(full)} rows have a full {n_ctx}-day context")
    return np.sort(np.random.default_rng(seed).choice(full, k, replace=False))


def col_names(levels=LEVELS, horizon=HORIZON):
    return [f"q{lv:g}_h{h}" for lv in levels for h in range(1, horizon + 1)]


def to_frame(q, index):
    """q is (rows, horizon, levels) -> the cache layout run_vol.py reads: one column per level and step."""
    q = np.asarray(q, dtype=np.float32)
    if q.shape[1:] != (HORIZON, len(LEVELS)):
        raise ValueError(f"expected (rows, {HORIZON}, {len(LEVELS)}), got {q.shape}")
    return pd.DataFrame(q.transpose(0, 2, 1).reshape(len(q), -1), index=index, columns=col_names())


def check(q, ctx):
    """Problems with a forecast block, as strings: non-finite values on rows with history, unsorted levels."""
    issues = []
    has = np.isfinite(ctx).any(axis=1)
    if not np.isfinite(q[has]).all():
        issues.append(f"{int((~np.isfinite(q[has])).any(axis=(1, 2)).sum())} rows with history have non-finite forecasts")
    if (np.diff(q[has], axis=2) < -1e-6).any():
        issues.append("quantile levels are not sorted")
    return issues


def batch_invariant(predict, ctxs, tol=1e-4):
    """Max abs change in each row's forecast between scoring the rows together and one at a time.

    A model that shares information across a batch (cross-learning) leaks other stocks' data into a row.
    The tolerance is relative to the forecasts' size, since float32 batch kernels round a little differently.
    """
    together = predict(ctxs)
    alone = np.concatenate([predict(ctxs[i:i + 1]) for i in range(len(ctxs))])
    if not np.array_equal(np.isfinite(together), np.isfinite(alone)) or not np.isfinite(together).any():
        return float("inf"), False
    gap = float(np.nanmax(np.abs(together - alone)))
    return gap, gap <= tol * max(1.0, float(np.nanmax(np.abs(together))))
