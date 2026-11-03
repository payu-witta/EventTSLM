import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from chronos.chronos2 import Chronos2CoreConfig
from exaone_forecast.finance import EXAONEFinance, EXAONEFinanceConfig
from volrisk import candidate, gpulock, harness, tsfm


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


LEVELS = [0.1, 0.5, 0.9]
FC = {"context_length": 64, "input_patch_size": 16, "input_patch_stride": 16, "output_patch_size": 16, "quantiles": LEVELS, "use_reg_token": True, "use_arcsinh": True, "max_output_patches": 2}


def tiny_chronos():
    return Chronos2CoreConfig(d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4, chronos_config=dict(FC))


def tiny_exaone():
    torch.manual_seed(0)
    cfg = EXAONEFinanceConfig(d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4, cnn_channels=16, mlp_variate_dim=16, forecasting_config=dict(FC))
    return EXAONEFinance(cfg).eval()


def toy_wide(n=320):
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2014-01-02", periods=n)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)), index=idx, columns=pd.Index(["A", "B", "C"], name="ticker"))
    return {"close": close, "aclose": close, "ahigh": close * 1.01, "alow": close * 0.99}


def fake_vix(monkeypatch, wide):
    idx = wide["close"].index
    ext = pd.DataFrame({"vix_close": 15 + np.arange(len(idx)) * 0.01}, index=idx)
    monkeypatch.setattr(harness, "load_external", lambda path, index: ext)


class TokenStub:
    def embed(self, inputs, batch_size):
        n = -(-max(len(c) for c in inputs) // 16)
        t = torch.arange(n + 2, dtype=torch.float32)[:, None].repeat(1, 768)
        return [t[None] for _ in inputs], None


class RunStub:
    quantiles = LEVELS

    def embed(self, inputs, batch_size):
        n = -(-max(len(c) for c in inputs) // 16)
        return [torch.full((1, n + 2, 768), float(c[-1])) for c in inputs], None


def run_args(tmp_path, **kw):
    base = {"series": "lpk1", "backbone": "chronos2", "embed": False, "random_init": None, "context": 64, "device": "cpu", "batch": 4, "limit": 0, "out": str(tmp_path)}
    return argparse.Namespace(**{**base, **kw})


def test_mkt_series_is_date_indexed_market_variance():
    mod = load_script()
    wide = toy_wide()
    s = mod.series(wide, "mkt")
    m = harness.log_returns(wide).mean(axis=1)
    assert s.shape == (len(m), 1)
    assert s.index.equals(wide["aclose"].index)
    np.testing.assert_allclose(s.iloc[:, 0].to_numpy(), candidate.l5(m ** 2).to_numpy())


def test_vix_series_is_log_close_on_session_index(monkeypatch):
    mod = load_script()
    wide = toy_wide()
    fake_vix(monkeypatch, wide)
    s = mod.series(wide, "vix")
    assert s.index.equals(wide["close"].index)
    np.testing.assert_allclose(s.iloc[:, 0].to_numpy(), np.log(15 + np.arange(len(s)) * 0.01))


@pytest.mark.parametrize("name", ["mkt", "vix"])
def test_market_contexts_right_aligned_without_future(name, monkeypatch):
    mod = load_script()
    wide = toy_wide()
    fake_vix(monkeypatch, wide)
    vals = mod.series(wide, name).to_numpy()
    pos = np.array([259, 280, 300])
    col = np.zeros(3, dtype=int)
    ctx = mod.make_contexts(vals, pos, col, 64)
    for c, p in zip(ctx, pos):
        assert len(c) == 64 and c[-1] == np.float32(vals[p, 0])
        np.testing.assert_array_equal(c, vals[p - 63:p + 1, 0].astype(np.float32))
    for c, p in zip(ctx, pos):
        bumped = vals.copy()
        bumped[p + 1:] += 1000
        np.testing.assert_array_equal(c, mod.make_contexts(bumped, [p], [0], 64)[0])


def test_pad_makes_every_context_full_width():
    mod = load_script()
    ctx = mod.make_contexts(toy_vals(), np.array([2, 20]), np.array([0, 1]), 8, pad=True)
    assert [len(c) for c in ctx] == [8, 8]
    assert np.isnan(ctx[0][:5]).all() and np.isfinite(ctx[0][5:]).all()


def test_pooling_variants_from_token_tensor():
    ctx = [np.arange(40, dtype=np.float32), np.arange(20, dtype=np.float32)]
    mean, last = tsfm.embed(TokenStub(), ctx)
    assert mean.shape == (2, 768) and last.shape == (2, 768)
    np.testing.assert_allclose(mean[:, 0], [2.0, 2.5])
    np.testing.assert_allclose(last[:, 0], [2.0, 2.0])


def test_embed_run_writes_two_float16_caches(tmp_path, monkeypatch):
    mod = load_script()
    wide = toy_wide()
    monkeypatch.setattr(harness, "load_wide", lambda path: wide)
    monkeypatch.setattr(tsfm, "load_chronos2", lambda device: RunStub())
    mod.run(run_args(tmp_path, series="mkt", embed=True))
    pos = np.arange(252, 315)
    want = mod.series(wide, "mkt").to_numpy()[pos, 0].astype(np.float16)
    for kind in ["emb", "emblast"]:
        df = pd.read_parquet(tmp_path / f"chronos2_{kind}_mkt_c64.parquet")
        assert df.index.name == "date" and df.index.is_unique and isinstance(df.index, pd.DatetimeIndex)
        assert len(df) == len(pos)
        assert list(df.columns) == [f"e{i}" for i in range(768)]
        assert (df.dtypes == np.float16).all()
        np.testing.assert_array_equal(df["e0"].to_numpy(), want)
        meta = json.loads((tmp_path / f"chronos2_{kind}_mkt_c64.json").read_text())
        assert meta["n_rows"] == len(pos) and meta["d_model"] == 768 and "pooling" in meta and len(meta["sha256"]) == 64
    assert not (tmp_path / "chronos2_mkt_c64.parquet").exists()


def test_random_init_run_names_and_manifest(tmp_path, monkeypatch):
    mod = load_script()
    wide = toy_wide()
    seen = []
    monkeypatch.setattr(harness, "load_wide", lambda path: wide)
    monkeypatch.setattr(tsfm, "random_chronos2", lambda device, seed: seen.append(seed) or RunStub())
    mod.run(run_args(tmp_path, random_init=0))
    assert seen == [0]
    df = pd.read_parquet(tmp_path / "chronos2rand_emb_lpk1_c64.parquet")
    assert df.index.names == ["date", "ticker"] and len(df) == 63 * 3
    assert (tmp_path / "chronos2rand_emblast_lpk1_c64.parquet").exists()
    meta = json.loads((tmp_path / "chronos2rand_emb_lpk1_c64.json").read_text())
    assert "random init" in meta["weights"] and "manual_seed(0)" in meta["weights"]


def test_random_init_weights_follow_seed():
    a = tsfm.random_chronos2("cpu", 0, tiny_chronos()).model
    b = tsfm.random_chronos2("cpu", 0, tiny_chronos()).model
    c = tsfm.random_chronos2("cpu", 1, tiny_chronos()).model
    assert not a.training
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa)


def test_exaone_columns_from_model_levels():
    mod = load_script()
    levels = tsfm.exaone_levels(tiny_exaone())
    assert levels == LEVELS
    names = mod.col_names(levels)
    assert len(names) == 15
    assert names[:2] == ["q0.1_h1", "q0.1_h2"] and names[-1] == "q0.9_h5"


def test_exaone_quantiles_shape_sorted_and_batch_stable():
    m = tiny_exaone()
    ctx = [np.random.default_rng(i).normal(size=40).astype(np.float32) for i in range(5)]
    q, levels = tsfm.exaone_quantiles(m, ctx, 5, 2)
    assert q.shape == (5, 5, 3) and levels == LEVELS
    assert (np.diff(q, axis=-1) >= 0).all()
    q1, _ = tsfm.exaone_quantiles(m, ctx, 5, 5)
    np.testing.assert_allclose(q, q1, atol=1e-5)


def test_exaone_hidden_pools_last_block_input():
    m = tiny_exaone()
    ctx = [np.random.default_rng(i).normal(size=64).astype(np.float32) for i in range(3)]
    got = []
    hook = m.encoder.block[-1].register_forward_pre_hook(lambda mod, a: got.append(a[0].detach()))
    with torch.no_grad():
        m(context=torch.from_numpy(np.stack(ctx)), num_output_patches=1)
    hook.remove()
    h = got[0]
    assert h.shape == (3, 6, 32)
    mean, last = tsfm.exaone_hidden(m, ctx)
    np.testing.assert_allclose(mean, h.mean(dim=1).numpy(), atol=1e-5)
    np.testing.assert_allclose(last, h[:, 3].numpy(), atol=1e-5)
    q, levels, mean2, last2 = tsfm.exaone_quantiles(m, ctx, 5, hidden=True)
    np.testing.assert_allclose(mean2, mean, atol=1e-6)
    np.testing.assert_allclose(last2, last, atol=1e-6)
    assert not m.encoder.block[-1]._forward_pre_hooks


def test_exaone_run_writes_quantiles_and_float16_embeddings(tmp_path, monkeypatch):
    mod = load_script()
    wide = toy_wide()
    monkeypatch.setattr(harness, "load_wide", lambda path: wide)
    monkeypatch.setattr(tsfm, "load_exaone", lambda device: tiny_exaone())
    mod.run(run_args(tmp_path, backbone="exaone", embed=True, limit=12))
    q = pd.read_parquet(tmp_path / "exaone_lpk1_c64_n12.parquet")
    assert list(q.columns) == mod.col_names(LEVELS) and len(q) == 12 and (q.dtypes == np.float32).all()
    for kind in ["emb", "emblast"]:
        df = pd.read_parquet(tmp_path / f"exaone_{kind}_lpk1_c64_n12.parquet")
        assert list(df.columns) == [f"e{i}" for i in range(32)] and (df.dtypes == np.float16).all()
        assert df.index.equals(q.index)
