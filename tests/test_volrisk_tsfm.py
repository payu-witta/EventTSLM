import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from volrisk import gpulock


def load_script():
    spec = importlib.util.spec_from_file_location("cache_tsfm", Path(__file__).resolve().parents[1] / "scripts" / "cache_tsfm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def paths(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    ledger = tmp_path / "logs" / "compute.tsv"
    monkeypatch.setattr(gpulock, "LOCK", lock)
    monkeypatch.setattr(gpulock, "LEDGER", ledger)
    return lock, ledger


def test_lock_written_and_removed(paths):
    lock, ledger = paths
    with gpulock.gpu("job a", 5):
        lines = lock.read_text().splitlines()
        assert len(lines) == 5
        assert lines[0] == gpulock.OWNER
        assert lines[1] == gpulock.ROOT.as_posix()
        assert lines[2] == str(os.getpid())
        assert pd.Timestamp(lines[4]) - pd.Timestamp(lines[3]) == pd.Timedelta(minutes=5)
    assert not lock.exists()


def test_ledger_header_once(paths):
    lock, ledger = paths
    with gpulock.gpu("job a", 1):
        pass
    with gpulock.gpu("job b", 1):
        pass
    rows = [r.split("\t") for r in ledger.read_text().splitlines()]
    assert rows[0] == ["start_utc", "end_utc", "minutes", "job"]
    assert [r[3] for r in rows[1:]] == ["job a", "job b"]
    assert float(rows[1][2]) >= 0
    assert len(rows[1][2].split(".")[1]) == 1


def test_refuses_foreign_lock(paths):
    lock, ledger = paths
    lock.write_text("Someone\nclone\n1\nstart\nend\n")
    with pytest.raises(RuntimeError, match="Someone"):
        with gpulock.gpu("job", 1):
            pytest.fail("body must not run")
    assert lock.read_text().startswith("Someone")
    assert not ledger.exists()


def test_lock_removed_when_body_raises(paths):
    lock, ledger = paths
    with pytest.raises(ValueError):
        with gpulock.gpu("job", 1):
            raise ValueError("boom")
    assert not lock.exists()
    assert len(ledger.read_text().splitlines()) == 2


def test_other_pid_lock_not_deleted(paths):
    lock, ledger = paths
    with gpulock.gpu("job", 1):
        lock.write_text("Other\nclone\n999999999\nstart\nend\n")
    assert lock.read_text().startswith("Other")
    assert len(ledger.read_text().splitlines()) == 2


def toy_vals():
    rng = np.random.default_rng(0)
    vals = rng.normal(size=(30, 3))
    vals[3, 1] = np.inf
    vals[4, 2] = np.nan
    return vals


def test_context_alignment_and_variable_length():
    mod = load_script()
    vals = toy_vals()
    pos = np.array([2, 9, 20])
    col = np.array([0, 1, 2])
    ctx = mod.make_contexts(vals, pos, col, 8)
    assert [len(c) for c in ctx] == [3, 8, 8]
    for c, p, j in zip(ctx, pos, col):
        want = vals[max(0, p - 7):p + 1, j]
        np.testing.assert_allclose(c, np.where(np.isfinite(want), want, np.nan).astype(np.float32))
    assert ctx[1][-1] == np.float32(vals[9, 1])


def test_context_non_finite_becomes_nan():
    mod = load_script()
    ctx = mod.make_contexts(toy_vals(), np.array([5, 5]), np.array([1, 2]), 8)
    assert np.isnan(ctx[0][3]) and np.isnan(ctx[1][4])
    assert np.isfinite(ctx[0]).sum() == 5


def test_context_ignores_future_values():
    mod = load_script()
    vals = toy_vals()
    pos = np.array([2, 9, 20])
    col = np.array([0, 1, 2])
    base = mod.make_contexts(vals, pos, col, 8)
    bumped = vals.copy()
    for p, j in zip(pos, col):
        bumped[p + 1:, j] += 1000
    for a, b in zip(base, mod.make_contexts(bumped, pos, col, 8)):
        np.testing.assert_array_equal(a, b)


class Stub:
    quantiles = [0.1, 0.5, 0.9]

    def predict(self, contexts, prediction_length, batch_size):
        return [torch.tensor([[[c[-1] + k + 10 * j] * prediction_length for j in range(3)]]).float().reshape(1, 3, prediction_length) for k, c in enumerate(contexts)]


def test_forecast_shape_and_columns():
    mod = load_script()
    vals = toy_vals()
    pos = np.array([5, 9, 12, 20, 25])
    col = np.array([0, 1, 2, 0, 1])
    arr, levels = mod.forecast(Stub(), vals, pos, col, 8, 2)
    names = mod.col_names(levels)
    assert arr.shape == (5, 15) and arr.dtype == np.float32
    assert names[:6] == ["q0.1_h1", "q0.1_h2", "q0.1_h3", "q0.1_h4", "q0.1_h5", "q0.5_h1"]
    assert names[-1] == "q0.9_h5"


def test_column_names_full_levels():
    mod = load_script()
    levels = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
    names = mod.col_names(levels)
    assert len(names) == 105 and len(set(names)) == 105
    assert "q0.01_h1" in names and "q0.15_h3" in names and "q0.99_h5" in names
