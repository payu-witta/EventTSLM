import contextlib
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pipeline.data import sessions
from volrisk import candidate, gpulock, harness

COLS = ["AAA", "BBB", "CCC"]
CHEAP = candidate.merge(candidate.CONFIG, {"params.min_data_in_leaf": 20, "rounds": 30, "early_stop": 5})
WINDOW = 22
GRU = {"model": "gru", "loss": "gamma", "gru.hidden": 8, "gru.window": WINDOW, "gru.epochs": 3, "gru.batch": 256, "gru.patience": 2}
MLP = {"model": "mlp", "extras.ticker_id": True, "mlp.epochs": 3, "mlp.batch": 256, "mlp.patience": 2}


@pytest.fixture(scope="module")
def toy():
    idx = sessions("2018-01-02", "2021-06-30")
    n = len(idx)
    rng = np.random.default_rng(0)
    scale = (1 + np.sin(np.arange(n) / 30))[:, None]
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)) * scale, axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.003, (n, 3)))
    high = np.maximum(open_, close) * np.exp(rng.uniform(0, 0.01, (n, 3)))
    low = np.minimum(open_, close) * np.exp(-rng.uniform(0, 0.01, (n, 3)))
    vol = rng.uniform(1e6, 2e6, (n, 3))
    wide = {k: pd.DataFrame(v, index=idx, columns=COLS) for k, v in [("aopen", open_), ("ahigh", high), ("alow", low), ("aclose", close), ("volume", vol)]}
    spx = 3000 * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
    ext = pd.DataFrame({"vix_close": 15 + 5 * np.sin(np.arange(n) / 50), "spx_high": spx * 1.004, "spx_low": spx * 0.996, "spx_close": spx}, index=idx)
    return wide, ext, harness.build_panel(wide)


@pytest.fixture(scope="module")
def feats(toy, tmp_path_factory):
    wide, ext, panel = toy
    path = tmp_path_factory.mktemp("ev") / "events.parquet"
    pd.DataFrame({"ticker": ["AAA", "BBB"], "accepted_et": ["2019-06-10 17:00:00", "2019-07-02 08:00:00"], "items": ["2.02", "2.02"]}).to_parquet(path)
    return candidate.features(wide, ext, panel, path)


@pytest.fixture(scope="module")
def seqs(toy):
    wide, ext, panel = toy
    return candidate.sequences(wide, ext, panel, WINDOW)


def build(feats, panel, idx, cfg):
    dates = panel.index.get_level_values("date")
    tr = np.asarray(dates <= idx[690])
    va = np.asarray(dates >= idx[700])
    X = feats[candidate.columns(cfg)]
    return X[tr], panel["y"].to_numpy()[tr], panel["rv_fwd"].to_numpy()[tr], dates[tr], X[va], tr, va


def gru_run(toy, feats, seqs, over, seed=0):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, GRU | over)
    X_tr, y, rv, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    return candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, seed, S_tr=seqs[tr], S_va=seqs[va]), va.sum()


def test_sequences_shape_dtype_and_names(toy, seqs):
    wide, ext, panel = toy
    assert seqs.shape == (len(panel), WINDOW, 7)
    assert seqs.dtype == np.float32
    assert np.isfinite(seqs).all()
    assert candidate.CONFIG["gru"] == {"hidden": 64, "window": 66, "epochs": 60, "lr": 1e-3, "batch": 1024, "patience": 8, "static": []}
    assert candidate.SEQ == ["lrv1", "lpk1", "lgap1", "r1", "mkt_lrv1", "lvix", "spx_lrv1"]


def test_sequences_right_aligned_by_hand(toy):
    wide, ext, panel = toy
    w = 66
    S = candidate.sequences(wide, ext, panel, w)
    eps = harness.EPS
    m = np.log(wide["aclose"] / wide["aclose"].shift(1)).mean(axis=1).to_numpy()
    sr = np.log(ext["spx_close"]).diff().to_numpy()
    for i in [400, 1100]:
        t = panel.index[i][1]
        p = panel["pos"].iloc[i]
        r = np.log(wide["aclose"][t] / wide["aclose"][t].shift(1)).to_numpy()
        h, l = wide["ahigh"][t].to_numpy(), wide["alow"][t].to_numpy()
        o, c = wide["aopen"][t].to_numpy(), wide["aclose"][t].to_numpy()
        for slot, q in [(w - 1, p), (0, p - w + 1), (10, p - w + 11)]:
            assert S[i, slot, 0] == pytest.approx(np.log(5 * r[q] ** 2 + eps), rel=1e-5)
            assert S[i, slot, 1] == pytest.approx(np.log(5 * np.log(h[q] / l[q]) ** 2 / (4 * np.log(2)) + eps), rel=1e-5)
            assert S[i, slot, 2] == pytest.approx(np.log(5 * np.log(o[q] / c[q - 1]) ** 2 + eps), rel=1e-5)
            assert S[i, slot, 3] == pytest.approx(r[q], abs=1e-7)
            assert S[i, slot, 4] == pytest.approx(np.log(5 * m[q] ** 2 + eps), rel=1e-5)
            assert S[i, slot, 5] == pytest.approx(np.log(ext["vix_close"].iloc[q]), rel=1e-5)
            assert S[i, slot, 6] == pytest.approx(np.log(5 * sr[q] ** 2 + eps), rel=1e-5)


def test_sequences_ignore_data_after_origin(toy, seqs):
    wide, ext, panel = toy
    cut = 600
    w2 = {k: v.copy() for k, v in wide.items()}
    for v in w2.values():
        v.iloc[cut + 1:] *= 1.1
    e2 = ext.copy()
    e2.iloc[cut + 1:] *= 1.2
    S2 = candidate.sequences(w2, e2, panel, WINDOW)
    before = panel["pos"].to_numpy() <= cut
    assert before.any() and (~before).any()
    np.testing.assert_array_equal(seqs[before], S2[before])
    assert not np.allclose(seqs[~before], S2[~before])


def test_sequences_window_longer_than_warmup_raises(toy):
    wide, ext, panel = toy
    with pytest.raises(ValueError):
        candidate.sequences(wide, ext, panel, harness.WARMUP + 1)
    assert candidate.sequences(wide, ext, panel, harness.WARMUP).shape[1] == harness.WARMUP


def test_market_wide_changes_only_the_market_channel(toy, seqs):
    wide, ext, panel = toy
    other = {"aclose": wide["aclose"] * np.exp(np.random.default_rng(1).normal(0, 0.01, wide["aclose"].shape))}
    S = candidate.sequences(wide, ext, panel, WINDOW, market_wide=other)
    k = candidate.SEQ.index("mkt_lrv1")
    rest = [j for j in range(len(candidate.SEQ)) if j != k]
    np.testing.assert_array_equal(S[:, :, rest], seqs[:, :, rest])
    assert not np.allclose(S[:, :, k], seqs[:, :, k])
    np.testing.assert_array_equal(candidate.sequences(wide, ext, panel, WINDOW, market_wide=wide), seqs)


@pytest.mark.filterwarnings("ignore:divide by zero")
def test_sequences_non_finite_becomes_nan(toy, seqs):
    wide, ext, panel = toy
    w2 = {k: v.copy() for k, v in wide.items()}
    w2["aopen"].iloc[400, 0] = 0.0
    S = candidate.sequences(w2, ext, panel, WINDOW)
    k = candidate.SEQ.index("lgap1")
    assert not np.isinf(S).any()
    assert np.isnan(S).sum() == np.isnan(S[:, :, k]).sum() == WINDOW
    rest = [j for j in range(len(candidate.SEQ)) if j != k]
    np.testing.assert_array_equal(S[:, :, rest], seqs[:, :, rest])


def mlp_data():
    rng = np.random.default_rng(2)
    n = 500
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    rv = np.full(n, 1e-3)
    y = np.log(rv + harness.EPS) + 1 + rng.normal(0, 1, n)
    idx = np.arange(400)
    return X.iloc[:400], y[:400], rv[:400], idx < 300, idx >= 300, X.iloc[400:]


def test_gamma_mlp_has_no_scalar():
    X_tr, y, rv, fit, tail, X_va = mlp_data()
    cfg = candidate.merge(candidate.CONFIG, {"loss": "gamma", "mlp.hidden": 8, "mlp.epochs": 150, "mlp.lr": 1e-2, "mlp.batch": 64, "mlp.patience": 150})
    f, ft, info = candidate.fit_mlp(X_tr, y, rv, fit, tail, X_va, cfg, 0)
    assert f.shape == (100,) and ft.shape == (tail.sum(),)
    assert np.isfinite(f).all() and (f > 0).all()
    np.testing.assert_allclose(f, np.full(100, 1e-3 + harness.EPS), rtol=0.05)
    np.testing.assert_allclose(ft, np.full(tail.sum(), 1e-3 + harness.EPS), rtol=0.05)
    assert info["loss"] == "gamma" and 1 <= info["epochs"] <= 150


def test_gamma_mlp_positive_finite_and_deterministic_on_toy(toy, feats):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, MLP | {"loss": "gamma"})
    X_tr, y, rv, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    f, info = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0)
    g, _ = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0)
    assert f.shape == (va.sum(),) and np.isfinite(f).all() and (f > 0).all()
    assert 1 <= info["epochs"] <= 3 and info["loss"] == "gamma"
    assert np.array_equal(f, g)


def test_l2_mlp_numbers_are_unchanged(toy, feats):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, MLP)
    X_tr, y, rv, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    f, info = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 3)
    assert info == {"epochs": 3, "loss": "l2"}
    assert f[:4] == pytest.approx([0.0003949220526626364, 0.00039381344461366107, 0.0003861506553321373, 0.0003696521474632672], rel=1e-5)
    assert f.sum() == pytest.approx(0.32341264293313066, rel=1e-5)
    assert np.log(f).mean() == pytest.approx(-7.429069865068725, rel=1e-5)


def test_gru_positive_finite_and_deterministic(toy, feats, seqs):
    (f, info), n = gru_run(toy, feats, seqs, {})
    (g, _), _ = gru_run(toy, feats, seqs, {})
    (h, _), _ = gru_run(toy, feats, seqs, {}, seed=1)
    assert f.shape == (n,) and f.dtype == np.float64
    assert np.isfinite(f).all() and (f > 0).all()
    assert 1 <= info["epochs"] <= 3 and info["device"] == "cpu" and info["loss"] == "gamma"
    assert np.array_equal(f, g)
    assert not np.allclose(f, h)


def test_gru_tail_forecasts_are_positive_and_finite(toy, feats, seqs):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, GRU)
    X_tr, y, rv, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    fit, tail = harness.inner_split(dates, pd.DatetimeIndex(dates).unique().sort_values())
    for loss in ["gamma", "l2"]:
        c = candidate.merge(cfg, {"loss": loss})
        f, ft, info = candidate.fit_gru(seqs[tr], X_tr, y, rv, fit, tail, seqs[va], X_va, c, 0)
        assert ft.shape == (tail.sum(),) and f.shape == (va.sum(),)
        assert np.isfinite(ft).all() and (ft > 0).all() and np.isfinite(f).all() and (f > 0).all()
        assert info["loss"] == loss


def test_gru_with_static_inputs(toy, feats, seqs):
    (f, _), n = gru_run(toy, feats, seqs, {"gru.static": ["since_er", "lvix"]})
    (g, _), _ = gru_run(toy, feats, seqs, {})
    assert f.shape == (n,) and np.isfinite(f).all() and (f > 0).all()
    assert not np.allclose(f, g)


def test_gru_missing_static_column_raises(toy, feats, seqs):
    with pytest.raises(ValueError, match="nope"):
        gru_run(toy, feats, seqs, {"gru.static": ["nope"]})


def test_gru_needs_sequences(toy, feats, seqs):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, GRU)
    X_tr, y, rv, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    for kw in [{}, {"S_tr": seqs[tr]}, {"S_va": seqs[va]}]:
        with pytest.raises(ValueError, match="gru needs S_tr and S_va"):
            candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0, **kw)


def test_gru_with_base_still_raises(toy, feats, seqs):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, GRU | {"base": "garch"})
    X_tr, y, rv, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    with pytest.raises(ValueError, match="base needs model lgb and loss gamma"):
        candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 0, S_tr=seqs[tr], S_va=seqs[va])


def test_fit_predict_dispatches_gru_and_keeps_avg_with(toy, feats, seqs, monkeypatch):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, GRU | {"avg_with": ["garch"]})
    X_tr, y, rv, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    seen = {}

    def spy(S_tr, X, yy, r, fit, tail, S_va, Xv, c, seed):
        seen["args"] = (S_tr, S_va, seed, len(yy))
        return np.full(len(S_va), 2.0), np.ones(tail.sum()), {"epochs": 1}

    monkeypatch.setattr(candidate, "fit_gru", spy)
    base = pd.DataFrame({"garch": np.full(va.sum(), 4.0)})
    f, info = candidate.fit_predict(X_tr, y, rv, dates, X_va, cfg, 7, base_va=base, S_tr=seqs[tr], S_va=seqs[va])
    assert np.array_equal(seen["args"][0], seqs[tr])
    assert seen["args"][1].shape == (va.sum(), WINDOW, 7) and seen["args"][2] == 7 and seen["args"][3] == tr.sum()
    assert f == pytest.approx(np.full(va.sum(), 3.0)) and info == {"epochs": 1}


def test_parameter_counts():
    assert sum(p.numel() for p in candidate.GRUNet(7, 0, 64).parameters()) == 18241


def load_runner():
    spec = importlib.util.spec_from_file_location("run_vol", Path(__file__).resolve().parents[1] / "scripts" / "run_vol.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def rv(tmp_path, monkeypatch):
    mod = load_runner()
    monkeypatch.setattr(mod, "runs", tmp_path)
    monkeypatch.setattr(mod, "ledger", tmp_path / "trials.tsv")
    monkeypatch.setattr(mod, "git_head", lambda: "abc1234")
    monkeypatch.setattr(mod, "code_hash", lambda: "c0de")
    monkeypatch.setattr(gpulock, "LOCK", tmp_path / "gpu.lock")
    return mod


def mk_rows(q):
    fr = [{"fold": str(y), "n_rows": 100, "qlike": v} for y, v in zip([2017, 2018, 2019], q)]
    return fr + [{"fold": "pooled", "n_rows": 300, "qlike": sum(q) / 3, "lo_pct": -1.0, "hi_pct": 1.0}]


def trial(rv, tmp_path, monkeypatch, device=None, fail=False, timeout=900):
    seen = {"calls": 0}

    def fake(cmd, **kw):
        seen["calls"] += 1
        seen["kw"] = kw
        if not fail:
            g = mk_rows([0.5] * 3)[-1] | {"rel_pct": -1.5, "lo_pct": -2.0, "hi_pct": -1.0}
            (tmp_path / "trials" / "t1" / "metrics.json").write_text(json.dumps({"rows": mk_rows([0.5] * 3), "rows_garch": [g], "info": {"2017": {"epochs": 5}}}))
        return SimpleNamespace(returncode=1 if fail else 0, stdout="", stderr="boom")

    monkeypatch.setattr(rv.subprocess, "run", fake)
    kw = {} if device is None else {"device": device}
    args = SimpleNamespace(name="t1", hypothesis="h", folds=[2017, 2018, 2019], seed=0, chain="neural", sets=['model="gru"'], timeout=timeout, **kw)
    rv.cmd_trial(args)
    tsv = [r.split("\t") for r in (tmp_path / "trials.tsv").read_text().splitlines()]
    return seen, dict(zip(tsv[0], tsv[1]))


@pytest.fixture
def noop_gpu(monkeypatch):
    calls = []

    @contextlib.contextmanager
    def gpu(job, minutes):
        calls.append((job, minutes))
        yield

    monkeypatch.setattr(gpulock, "gpu", gpu)
    return calls


def test_cuda_trial_passes_device_env_and_notes_gpu_minutes(rv, tmp_path, monkeypatch, noop_gpu):
    seen, row = trial(rv, tmp_path, monkeypatch, "cuda")
    env = seen["kw"]["env"]
    assert env["VOLRISK_DEVICE"] == "cuda" and env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["PATH"] == os.environ["PATH"]
    assert noop_gpu == [("trial t1", 15.0)]
    assert row["status"] == "keep" and re.search(r" timeout=900 device=cuda gpu_min=\d+\.\d$", row["note"])


def test_cuda_crash_note_has_device(rv, tmp_path, monkeypatch, noop_gpu):
    _, row = trial(rv, tmp_path, monkeypatch, "cuda", fail=True)
    assert row["status"] == "crash" and re.search(r" device=cuda gpu_min=\d+\.\d$", row["note"])


def test_cpu_trial_is_unchanged(rv, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("gpu lock used on the cpu path")

    monkeypatch.setattr(gpulock, "gpu", boom)
    for device in [None, "cpu"]:
        seen, row = trial(rv, tmp_path, monkeypatch, device)
        assert seen["kw"]["env"] is None and seen["kw"]["timeout"] == 900
        assert "device" not in row["note"] and "gpu_min" not in row["note"]
        (tmp_path / "trials.tsv").unlink()
        shutil.rmtree(tmp_path / "trials")


def test_cuda_trial_with_lock_held_exits_without_ledger_or_folder(rv, tmp_path, monkeypatch, capsys):
    gpulock.LOCK.write_text("Scientist A\nsomewhere\n123\n", encoding="utf-8")
    monkeypatch.setattr(rv.subprocess, "run", lambda *a, **k: pytest.fail("child started under a held lock"))
    args = SimpleNamespace(name="t1", hypothesis="h", folds=[2017], seed=0, chain="neural", sets=[], timeout=900, device="cuda")
    with pytest.raises(SystemExit) as e:
        rv.cmd_trial(args)
    assert e.value.code == 1
    assert "Scientist A" in capsys.readouterr().out
    assert not (tmp_path / "trials.tsv").exists() and not (tmp_path / "trials").exists()
    assert gpulock.LOCK.read_text(encoding="utf-8").startswith("Scientist A")


def test_cuda_trial_exits_when_the_lock_appears_at_entry(rv, tmp_path, monkeypatch, capsys):
    @contextlib.contextmanager
    def gpu(job, minutes):
        raise RuntimeError("taken a moment ago")
        yield

    monkeypatch.setattr(gpulock, "gpu", gpu)
    monkeypatch.setattr(rv.subprocess, "run", lambda *a, **k: pytest.fail("child started under a held lock"))
    args = SimpleNamespace(name="t1", hypothesis="h", folds=[2017], seed=0, chain="neural", sets=[], timeout=900, device="cuda")
    with pytest.raises(SystemExit) as e:
        rv.cmd_trial(args)
    assert e.value.code == 1 and "taken a moment ago" in capsys.readouterr().out
    assert not (tmp_path / "trials.tsv").exists()


def test_cuda_trial_with_the_real_lock_releases_it(rv, tmp_path, monkeypatch):
    monkeypatch.setattr(gpulock, "LEDGER", tmp_path / "compute.tsv")
    seen, row = trial(rv, tmp_path, monkeypatch, "cuda")
    assert not gpulock.LOCK.exists() and seen["calls"] == 1
    assert (tmp_path / "compute.tsv").read_text().splitlines()[1].endswith("\ttrial t1")


def test_module_top_sets_cuda_visibility_from_the_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    monkeypatch.delenv("VOLRISK_DEVICE", raising=False)
    load_runner()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    monkeypatch.setenv("VOLRISK_DEVICE", "cpu")
    load_runner()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    monkeypatch.setenv("VOLRISK_DEVICE", "cuda")
    load_runner()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("model", ["gru", "mlp"])
def test_child_builds_sequences_only_for_gru(rv, tmp_path, monkeypatch, toy, feats, model):
    wide, ext, panel = toy
    cfg = candidate.merge(candidate.CONFIG, {"model": model, "loss": "gamma", "gru.window": WINDOW})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "trials" / "c1").mkdir(parents=True)
    seen = {}

    def fit(X_tr, y, r, d, X_va, c, seed, **kw):
        seen["kw"] = kw
        seen["n"] = len(X_va)
        return np.full(len(X_va), 1e-3), {"epochs": 1}

    def bases(year, p, tr, va, c):
        return None, pd.DataFrame({"har_pooled": np.full(va.sum(), 1e-3), "garch": np.full(va.sum(), 1.2e-3)}, index=p.index[va])

    real = harness.folds
    monkeypatch.setattr(harness, "folds", lambda p: real(p, [2020]))
    monkeypatch.setattr(rv, "load", lambda: (wide, panel, ext))
    monkeypatch.setattr(rv, "load_bases", bases)
    monkeypatch.setattr(candidate, "features", lambda *a, **k: feats)
    monkeypatch.setattr(candidate, "fit_predict", fit)
    rv.cmd_child(SimpleNamespace(config=str(tmp_path / "config.json"), name="c1", folds=[2020], seed=0))
    if model == "gru":
        assert set(seen["kw"]) == {"base_va", "base_tr", "tk_tr", "tk_va", "S_tr", "S_va"}
        assert seen["kw"]["S_va"].shape == (seen["n"], WINDOW, 7)
        assert seen["kw"]["S_tr"].shape[1:] == (WINDOW, 7)
        np.testing.assert_array_equal(seen["kw"]["S_va"], candidate.sequences(wide, ext, panel, WINDOW)[panel.index.get_level_values("date").year == 2020])
    else:
        assert set(seen["kw"]) == {"base_va", "base_tr", "tk_tr", "tk_va"}


LEVELS = [0.1, 0.5, 0.9]
TSFM = {"model": "tsfm"}


def qframe(lv, index=None, order=None):
    cols = {f"q{q}_h{h + 1}": np.log(np.array([r[i] for r in lv]) * (h + 1.0)) for i, q in enumerate(LEVELS) for h in range(5)}
    df = pd.DataFrame(cols, index=index)
    return df[order] if order else df


def tsfm_hand(agg, rv_vals=(9.0, 18.0, 5.0, 7.0)):
    cfg = candidate.merge(candidate.CONFIG, {"tsfm.agg": agg})
    s_tr = qframe([(1, 2, 6), (1, 3, 5), (2, 4, 6), (1, 1, 4)])
    s_va = qframe([(3, 3, 3), (1, 2, 9)])
    fit = np.array([True, True, False, False])
    tail = np.array([False, False, True, False])
    return candidate.fit_tsfm(s_tr, np.zeros(4), np.array(rv_vals), fit, tail, s_va, cfg)


def test_tsfm_mean_by_hand():
    f, ft, info = tsfm_hand("mean")
    assert f == pytest.approx([13.5, 18.0], rel=1e-5)
    assert ft == pytest.approx([18.0], rel=1e-5)
    assert info == {"c": pytest.approx(1.5, rel=1e-5), "agg": "mean", "cache": "chronos2_lpk1_c512"}


def test_tsfm_median_by_hand():
    f, ft, info = tsfm_hand("median")
    assert f == pytest.approx([15.75, 10.5], rel=1e-5)
    assert ft == pytest.approx([21.0], rel=1e-5)
    assert info["c"] == pytest.approx(1.75, rel=1e-5) and info["agg"] == "median"


def test_tsfm_c_uses_fit_rows_only():
    a = tsfm_hand("mean")
    b = tsfm_hand("mean", (9.0, 18.0, 500.0, 0.001))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def test_tsfm_reads_levels_and_steps_by_name():
    cfg = candidate.merge(candidate.CONFIG, {"tsfm.agg": "median"})
    lv = [(1, 2, 6), (1, 3, 5)]
    order = [f"q{q}_h{h}" for h in [5, 3, 1, 4, 2] for q in [0.9, 0.5, 0.1]]
    a = qframe(lv)
    b = qframe(lv, order=order)
    fit = np.array([True, True])
    r = np.array([9.0, 18.0])
    assert np.array_equal(candidate.fit_tsfm(a, r, r, fit, fit, a, cfg)[0], candidate.fit_tsfm(b, r, r, fit, fit, b, cfg)[0])


def test_tsfm_floors_the_raw_forecast():
    cfg = candidate.merge(candidate.CONFIG, {})
    s = pd.DataFrame(-60.0, index=range(2), columns=qframe([(1, 1, 1)]).columns)
    fit = np.array([True, True])
    f, ft, info = candidate.fit_tsfm(s, np.zeros(2), np.array([1e-3, 1e-3]), fit, fit, s, cfg)
    assert info["c"] == pytest.approx((1e-3 + harness.EPS) / harness.EPS)
    assert f == pytest.approx([1e-3 + harness.EPS] * 2)


def test_tsfm_unknown_agg_raises():
    with pytest.raises(ValueError, match="unknown tsfm agg max"):
        tsfm_hand("max")


@pytest.mark.parametrize("which", ["train", "val"])
def test_tsfm_non_finite_raises_with_the_count(which):
    cfg = candidate.merge(candidate.CONFIG, {})
    s_tr = qframe([(1, 2, 6)] * 4)
    s_va = qframe([(1, 2, 6)] * 3)
    bad = s_tr if which == "train" else s_va
    bad.loc[[0, 2], "q0.1_h3"] = np.nan
    fit = np.array([True, True, False, False])
    with pytest.raises(ValueError, match="2 non-finite"):
        candidate.fit_tsfm(s_tr, np.zeros(4), np.ones(4), fit, ~fit, s_va, cfg)


def tsfm_run(toy, feats, over=None, seed=0):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, TSFM | (over or {}))
    X_tr, y, r, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    rng = np.random.default_rng(3)
    lv = rng.uniform(1e-4, 1e-3, (len(panel), 3)) * np.array([0.5, 1.0, 2.0])
    S = qframe(list(lv), index=panel.index)
    base_tr = pd.DataFrame({"garch": np.full(tr.sum(), 4e-4)})
    base_va = pd.DataFrame({"garch": np.full(va.sum(), 4e-4)})
    return candidate.fit_predict(X_tr, y, r, dates, X_va, cfg, seed, base_va=base_va, base_tr=base_tr, S_tr=S[tr], S_va=S[va]), (X_tr, y, r, dates, S[tr], S[va], cfg)


def test_fit_predict_dispatches_tsfm(toy, feats):
    (f, info), (X_tr, y, r, dates, s_tr, s_va, cfg) = tsfm_run(toy, feats)
    fit, tail = harness.inner_split(dates, pd.DatetimeIndex(dates).unique().sort_values())
    g, gt, ginfo = candidate.fit_tsfm(s_tr, y, r, fit, tail, s_va, cfg)
    assert np.array_equal(f, g) and info == ginfo
    assert f.shape == (len(s_va),) and np.isfinite(f).all() and (f > 0).all()


def test_tsfm_needs_both_frames(toy, feats):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, TSFM)
    X_tr, y, r, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    S = qframe([(1, 2, 6)] * len(panel), index=panel.index)
    for kw in [{}, {"S_tr": S[tr]}, {"S_va": S[va]}]:
        with pytest.raises(ValueError, match="tsfm needs S_tr and S_va"):
            candidate.fit_predict(X_tr, y, r, dates, X_va, cfg, 0, **kw)


def test_tsfm_with_base_still_raises(toy, feats):
    with pytest.raises(ValueError, match="base needs model lgb and loss gamma"):
        tsfm_run(toy, feats, {"base": "garch"})


def test_tsfm_keeps_avg_with_and_blend_with(toy, feats):
    (f, _), _ = tsfm_run(toy, feats)
    (g, _), _ = tsfm_run(toy, feats, {"avg_with": ["garch"]})
    assert g == pytest.approx((f + 4e-4) / 2)
    (h, hinfo), _ = tsfm_run(toy, feats, {"blend_with": "garch", "blend_grid": [1.0]})
    assert h == pytest.approx(f, rel=1e-12) and hinfo["w"] == 1.0 and hinfo["agg"] == "mean"
    (k, kinfo), _ = tsfm_run(toy, feats, {"avg_with": ["garch"], "blend_with": "garch", "blend_grid": [1.0]})
    assert k == pytest.approx(g, rel=1e-12) and kinfo["w"] == 1.0


def child_tsfm(rv, tmp_path, monkeypatch, toy, feats, drop=0, write=True):
    wide, ext, panel = toy
    cfg = candidate.merge(candidate.CONFIG, {"model": "tsfm", "tsfm.cache": "toycache"})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "trials" / "c1").mkdir(parents=True)
    (tmp_path / "tsfm").mkdir()
    rng = np.random.default_rng(5)
    lv = rng.uniform(1e-4, 1e-3, (len(panel), 3)) * np.array([0.5, 1.0, 2.0])
    S = qframe(list(lv), index=panel.index).astype("float32")
    if write:
        S.iloc[::-1].iloc[drop:].to_parquet(tmp_path / "tsfm" / "toycache.parquet")
        (tmp_path / "tsfm" / "toycache.json").write_text(json.dumps({"sha256": "ab" * 32}))
    seen = {}

    def fit(X_tr, y, r, d, X_va, c, seed, **kw):
        seen["kw"] = kw
        return np.full(len(X_va), 1e-3), {"epochs": 1}

    def bases(year, p, tr, va, c):
        return None, pd.DataFrame({"har_pooled": np.full(va.sum(), 1e-3), "garch": np.full(va.sum(), 1.2e-3)}, index=p.index[va])

    real = harness.folds
    monkeypatch.setattr(harness, "folds", lambda p: real(p, [2020]))
    monkeypatch.setattr(rv, "load", lambda: (wide, panel, ext))
    monkeypatch.setattr(rv, "load_bases", bases)
    monkeypatch.setattr(candidate, "features", lambda *a, **k: feats)
    monkeypatch.setattr(candidate, "fit_predict", fit)

    def run():
        rv.cmd_child(SimpleNamespace(config=str(tmp_path / "config.json"), name="c1", folds=[2020], seed=0))

    return run, seen, S, panel


def test_child_passes_the_reindexed_tsfm_cache(rv, tmp_path, monkeypatch, toy, feats):
    run, seen, S, panel = child_tsfm(rv, tmp_path, monkeypatch, toy, feats)
    run()
    assert set(seen["kw"]) == {"base_va", "base_tr", "tk_tr", "tk_va", "S_tr", "S_va"}
    (year, tr, va), = harness.folds(panel)
    pd.testing.assert_frame_equal(seen["kw"]["S_tr"], S[tr])
    pd.testing.assert_frame_equal(seen["kw"]["S_va"], S[va])
    info = json.loads((tmp_path / "trials" / "c1" / "metrics.json").read_text())["info"]
    assert info["2020"] == {"epochs": 1, "cache_sha": "ab" * 6}
    assert "2020:epochs=1/cache_sha=" + "ab" * 6 == rv.info_note(info)


def test_child_tsfm_missing_rows_raise_with_the_count(rv, tmp_path, monkeypatch, toy, feats):
    run, seen, S, panel = child_tsfm(rv, tmp_path, monkeypatch, toy, feats, drop=3)
    with pytest.raises(ValueError, match="3 panel rows missing"):
        run()
    assert not seen


def test_child_tsfm_missing_file_raises(rv, tmp_path, monkeypatch, toy, feats):
    run, seen, S, panel = child_tsfm(rv, tmp_path, monkeypatch, toy, feats, write=False)
    with pytest.raises(FileNotFoundError, match="toycache.parquet"):
        run()


def cal_data(toy, feats, over, bases=False):
    wide, ext, panel = toy
    cfg = candidate.merge(CHEAP, {"loss": "gamma"} | over)
    X_tr, y, r, dates, X_va, tr, va = build(feats, panel, wide["aclose"].index, cfg)
    tick = panel.index.get_level_values("ticker").to_numpy()
    kw = {"tk_tr": tick[tr], "tk_va": tick[va]}
    if bases:
        kw |= {"base_tr": pd.DataFrame({"garch": np.full(tr.sum(), 4e-4)}), "base_va": pd.DataFrame({"garch": np.full(va.sum(), 4e-4)})}
    return cfg, (X_tr, y, r, dates, X_va), kw


def cal_fit_forecasts(cfg, args, init=None):
    X_tr, y, r, dates, X_va = args
    fit, tail = harness.inner_split(dates, pd.DatetimeIndex(dates).unique().sort_values())
    f = candidate.fit_lgb(X_tr, y, r, fit, tail, pd.concat([X_va, X_tr[fit]]), cfg, 0, init)[0]
    return f[:len(X_va)], f[len(X_va):], fit, r


def test_cal_uniform_multiplies_by_the_fit_row_scalar(toy, feats):
    cfg, args, kw = cal_data(toy, feats, {"cal": "uniform"})
    f, info = candidate.fit_predict(*args, cfg, 0, **kw)
    f0, i0 = candidate.fit_predict(*args, candidate.merge(cfg, {"cal": None}), 0)
    fv, f_fit, fit, r = cal_fit_forecasts(cfg, args)
    c = harness.calibrate(r[fit], f_fit)
    assert np.array_equal(fv, f0)
    assert f == pytest.approx(c * f0, rel=1e-12)
    assert info == i0 | {"cal": "uniform", "c": pytest.approx(c)}
    assert "cal" not in i0


def test_cal_uniform_with_a_base_extends_the_init_score(toy, feats):
    cfg, args, kw = cal_data(toy, feats, {"cal": "uniform", "base": "garch"}, bases=True)
    f, info = candidate.fit_predict(*args, cfg, 0, **kw)
    f0, _ = candidate.fit_predict(*args, candidate.merge(cfg, {"cal": None}), 0, base_tr=kw["base_tr"], base_va=kw["base_va"])
    b = np.full(len(args[0]), 4e-4)
    fit, tail = harness.inner_split(args[3], pd.DatetimeIndex(args[3]).unique().sort_values())
    init = (b[fit], b[tail], np.full(len(args[4]) + fit.sum(), 4e-4))
    fv, f_fit, _, r = cal_fit_forecasts(cfg, args, init)
    c = harness.calibrate(r[fit], f_fit)
    assert np.array_equal(fv, f0)
    assert f == pytest.approx(c * f0, rel=1e-12) and info["c"] == pytest.approx(c) and info["base"] == "garch"


def test_cal_ticker_gives_per_ticker_factors_with_uniform_fallback(toy, feats):
    cfg, args, kw = cal_data(toy, feats, {"cal": "ticker"})
    f0, _ = candidate.fit_predict(*args, candidate.merge(cfg, {"cal": None}), 0)
    fv, f_fit, fit, r = cal_fit_forecasts(cfg, args)
    t_fit = kw["tk_tr"][fit]
    cs = {t: harness.calibrate(r[fit][t_fit == t], f_fit[t_fit == t]) for t in COLS}
    c = harness.calibrate(r[fit], f_fit)
    assert len({round(v, 6) for v in cs.values()}) == 3
    f, info = candidate.fit_predict(*args, cfg, 0, **kw)
    assert f == pytest.approx(np.array([cs[t] for t in kw["tk_va"]]) * f0, rel=1e-12)
    assert info["cal"] == "ticker" and info["c"] == pytest.approx(c)
    unseen = np.where(kw["tk_va"] == "CCC", "ZZZ", kw["tk_va"])
    g, _ = candidate.fit_predict(*args, cfg, 0, tk_tr=kw["tk_tr"], tk_va=unseen)
    want = np.array([cs.get(t, c) for t in unseen])
    assert (unseen == "ZZZ").any() and g == pytest.approx(want * f0, rel=1e-12)


@pytest.mark.parametrize("cal", ["uniform", "ticker"])
def test_cal_scales_the_tail_forecasts(toy, feats, monkeypatch, cal):
    cfg, args, kw = cal_data(toy, feats, {"cal": cal, "blend_with": "garch", "blend_grid": [1.0]}, bases=True)
    X_tr, y, r, dates, X_va = args
    fit, tail = harness.inner_split(dates, pd.DatetimeIndex(dates).unique().sort_values())
    n = len(X_va)
    f_all = np.linspace(1e-3, 3e-3, n + fit.sum())
    seen = {}

    def stub(*a):
        return f_all, np.full(tail.sum(), 2e-3), {"best_iter": 1}

    def spy(rv, pred):
        seen["pred"] = pred
        return 0.0

    monkeypatch.setattr(candidate, "fit_lgb", stub)
    monkeypatch.setattr(harness, "qlike", spy)
    f, info = candidate.fit_predict(*args, cfg, 0, **kw)
    f_fit = f_all[n:]
    c = harness.calibrate(r[fit], f_fit)
    if cal == "uniform":
        want_t = np.full(tail.sum(), c * 2e-3)
        want_v = c * f_all[:n]
    else:
        t_fit = kw["tk_tr"][fit]
        cs = {t: harness.calibrate(r[fit][t_fit == t], f_fit[t_fit == t]) for t in COLS}
        want_t = np.array([cs[t] for t in kw["tk_tr"][tail]]) * 2e-3
        want_v = np.array([cs[t] for t in kw["tk_va"]]) * f_all[:n]
    assert seen["pred"] == pytest.approx(want_t, rel=1e-9)
    assert f == pytest.approx(want_v, rel=1e-9)


def test_cal_requires_lgb(toy, feats):
    cfg, args, kw = cal_data(toy, feats, MLP | {"cal": "uniform"})
    with pytest.raises(ValueError, match="cal supports model lgb only"):
        candidate.fit_predict(*args, cfg, 0, **kw)


def test_cal_ticker_requires_tickers_and_unknown_cal_raises(toy, feats):
    cfg, args, kw = cal_data(toy, feats, {"cal": "ticker"})
    for k in [{}, {"tk_tr": kw["tk_tr"]}, {"tk_va": kw["tk_va"]}]:
        with pytest.raises(ValueError, match="cal ticker needs tk_tr and tk_va"):
            candidate.fit_predict(*args, cfg, 0, **k)
    with pytest.raises(ValueError, match="unknown cal pooled"):
        candidate.fit_predict(*args, candidate.merge(cfg, {"cal": "pooled"}), 0, **kw)


def test_cal_default_is_off_and_leaves_forecasts_alone(toy, feats):
    assert candidate.CONFIG["cal"] is None
    cfg, args, kw = cal_data(toy, feats, {})
    f, info = candidate.fit_predict(*args, cfg, 0, **kw)
    g, _ = candidate.fit_predict(*args, cfg, 0)
    assert np.array_equal(f, g) and set(info) == {"best_iter"}


def test_missing_base_column_names_the_base_and_the_fix(toy, feats):
    cfg, args, kw = cal_data(toy, feats, {"base": "har_cal"}, bases=True)
    with pytest.raises(KeyError, match="har_cal.*rerun the bases subcommand"):
        candidate.fit_predict(*args, cfg, 0, base_tr=kw["base_tr"], base_va=kw["base_va"])


def hand_frame():
    lo = np.array([-1.0, -2.0, -1.0, -1.0, -1.0])
    mid = np.array([0.0, -0.5, 0.5, 0.2, 0.1])
    hi = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    cols = {}
    for h in range(5):
        for q, v in [(0.9, hi), (0.1, lo), (0.5, mid)]:
            cols[f"q{q}_h{h + 1}"] = [v[h], v[h] + 1.0]
    return pd.DataFrame(cols, index=pd.Index(["a", "b"], name="k")), lo, mid, hi


def test_tsfm_features_by_hand():
    S, lo, mid, hi = hand_frame()
    out = candidate.tsfm_features(S, "z_")
    assert list(out.columns) == ["z_med", "z_mean", "z_spread"] and out.index.equals(S.index)
    med = np.exp(mid).sum() / harness.H
    mean = ((np.exp(lo) + np.exp(mid) + np.exp(hi)) / 3).sum() / harness.H
    assert out["z_med"].to_numpy() == pytest.approx(np.log([med, med * np.e]), rel=1e-12)
    assert out["z_mean"].to_numpy() == pytest.approx(np.log([mean, mean * np.e]), rel=1e-12)
    assert out["z_spread"].to_numpy() == pytest.approx([3.2, 3.2], rel=1e-12)
    raw = [candidate.tsfm_raw(S, "median"), candidate.tsfm_raw(S, "mean")]
    assert np.array_equal(out["z_med"], np.log(raw[0])) and np.array_equal(out["z_mean"], np.log(raw[1]))


def test_tsfm_features_read_columns_by_name_and_need_both_tails():
    S = hand_frame()[0]
    order = [f"q{q}_h{h}" for h in [5, 2, 1, 4, 3] for q in [0.5, 0.9, 0.1]]
    pd.testing.assert_frame_equal(candidate.tsfm_features(S[order], "z_"), candidate.tsfm_features(S, "z_"))
    with pytest.raises(ValueError, match="no q0.1 or q0.9"):
        candidate.tsfm_features(S.drop(columns=["q0.9_h4"]), "z_")


def test_groups_extend_config_and_stay_out_of_all():
    assert candidate.GROUPS["tsfm"] == ["ltsfm_med", "ltsfm_mean", "tsfm_spread"]
    assert candidate.GROUPS["tsfm_mkt"] == ["ltsfm_mkt_med", "ltsfm_vix_med"]
    assert candidate.CONFIG["groups"]["tsfm"] is False and candidate.CONFIG["groups"]["tsfm_mkt"] is False
    assert candidate.CONFIG["tsfm"] == {"cache": "chronos2_lpk1_c512", "agg": "mean", "mkt_cache": "chronos2_mkt_c512", "vix_cache": "chronos2_vix_c512"}
    assert not set(candidate.ALL) & set(candidate.GROUPS["tsfm"] + candidate.GROUPS["tsfm_mkt"])
    on = candidate.merge(candidate.CONFIG, {"groups.tsfm": True, "groups.tsfm_mkt": True})
    assert candidate.columns(on) == candidate.columns(candidate.CONFIG) + candidate.GROUPS["tsfm"] + candidate.GROUPS["tsfm_mkt"]


def child_run(rv, tmp_path, monkeypatch, toy, feats, over, caches):
    wide, ext, panel = toy
    cfg = candidate.merge(candidate.CONFIG, over)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "trials" / "c1").mkdir(parents=True)
    (tmp_path / "tsfm").mkdir()
    for name, df in caches.items():
        df.to_parquet(tmp_path / "tsfm" / f"{name}.parquet")
        (tmp_path / "tsfm" / f"{name}.json").write_text(json.dumps({"sha256": "cd" * 32}))
    seen = {}

    def fit(X_tr, y, r, d, X_va, c, seed, **kw):
        seen.update(X_tr=X_tr, X_va=X_va, kw=kw)
        return np.full(len(X_va), 1e-3), {"epochs": 1}

    def bases(year, p, tr, va, c):
        return None, pd.DataFrame({"har_pooled": np.full(va.sum(), 1e-3), "garch": np.full(va.sum(), 1.2e-3)}, index=p.index[va])

    real = harness.folds
    monkeypatch.setattr(harness, "folds", lambda p: real(p, [2020]))
    monkeypatch.setattr(rv, "load", lambda: (wide, panel, ext))
    monkeypatch.setattr(rv, "load_bases", bases)
    monkeypatch.setattr(candidate, "features", lambda *a, **k: feats)
    monkeypatch.setattr(candidate, "fit_predict", fit)
    rv.cmd_child(SimpleNamespace(config=str(tmp_path / "config.json"), name="c1", folds=[2020], seed=0))
    return seen, cfg, panel


def level_cache(index, seed):
    lv = np.random.default_rng(seed).uniform(1e-4, 1e-3, (len(index), 3)) * np.array([0.5, 1.0, 2.0])
    return qframe(list(lv), index=index).astype("float32")


GROUP_OVER = {"groups.tsfm": True, "groups.tsfm_mkt": True, "tsfm.cache": "toylpk", "tsfm.mkt_cache": "toymkt", "tsfm.vix_cache": "toyvix"}


def group_caches(panel, drop_rows=0, drop_dates=0):
    dates = panel.index.get_level_values("date").unique()
    return {"toylpk": level_cache(panel.index, 1).iloc[::-1].iloc[drop_rows:], "toymkt": level_cache(dates, 2).iloc[::-1].iloc[drop_dates:], "toyvix": level_cache(dates, 3)}


def test_child_joins_the_zero_shot_groups_in_column_order(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    seen, cfg, panel = child_run(rv, tmp_path, monkeypatch, toy, feats, GROUP_OVER, group_caches(panel))
    (year, tr, va), = harness.folds(panel)
    cols = candidate.columns(cfg)
    assert cols[-5:] == ["ltsfm_med", "ltsfm_mean", "tsfm_spread", "ltsfm_mkt_med", "ltsfm_vix_med"]
    assert list(seen["X_tr"].columns) == cols and list(seen["X_va"].columns) == cols
    own = candidate.tsfm_features(level_cache(panel.index, 1), "ltsfm_").set_axis(candidate.GROUPS["tsfm"], axis=1)
    dates = panel.index.get_level_values("date")
    mkt = candidate.tsfm_features(level_cache(dates.unique(), 2), "m_")["m_med"].reindex(dates).to_numpy()
    vix = candidate.tsfm_features(level_cache(dates.unique(), 3), "m_")["m_med"].reindex(dates).to_numpy()
    for mask, X in [(tr, seen["X_tr"]), (va, seen["X_va"])]:
        np.testing.assert_allclose(X[candidate.GROUPS["tsfm"]].to_numpy(), own.to_numpy()[mask], rtol=1e-12)
        np.testing.assert_allclose(X["ltsfm_mkt_med"], mkt[mask], rtol=1e-12)
        np.testing.assert_allclose(X["ltsfm_vix_med"], vix[mask], rtol=1e-12)
    assert not np.allclose(mkt, vix)
    pd.testing.assert_frame_equal(seen["X_va"][candidate.columns(candidate.CONFIG)], feats[candidate.columns(candidate.CONFIG)][va])
    assert set(seen["kw"]) == {"base_va", "base_tr", "tk_tr", "tk_va"}


def test_child_market_group_alone_does_not_need_the_lpk1_cache(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    caches = group_caches(panel)
    del caches["toylpk"]
    seen, cfg, panel = child_run(rv, tmp_path, monkeypatch, toy, feats, GROUP_OVER | {"groups.tsfm": False}, caches)
    assert list(seen["X_tr"].columns) == candidate.columns(cfg) and "ltsfm_med" not in seen["X_tr"].columns


def test_child_group_features_leave_the_shared_frame_alone(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    before = list(feats.columns)
    child_run(rv, tmp_path, monkeypatch, toy, feats, GROUP_OVER, group_caches(panel))
    assert list(feats.columns) == before


def test_child_group_missing_rows_or_dates_raise(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    with pytest.raises(ValueError, match="3 panel rows missing from toylpk.parquet"):
        child_run(rv, tmp_path, monkeypatch, toy, feats, GROUP_OVER, group_caches(panel, drop_rows=3))


def test_child_group_missing_dates_raise(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    with pytest.raises(ValueError, match="2 panel dates missing from toymkt.parquet"):
        child_run(rv, tmp_path, monkeypatch, toy, feats, GROUP_OVER, group_caches(panel, drop_dates=2))


def test_bases_passes_the_features_to_the_harness(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    year = panel.index.get_level_values("date").year
    tr, va = np.asarray(year < 2020), np.asarray(year == 2020)
    seen = {}

    def fake(w, p, train, val, X=None):
        seen["X"] = X
        return pd.DataFrame({"garch": 1.0}, index=p.index[train]), pd.DataFrame({"garch": 1.0}, index=p.index[val])

    monkeypatch.setattr(harness, "bases", fake)
    monkeypatch.setattr(harness, "folds", lambda p: [(2020, tr, va)])
    monkeypatch.setattr(rv, "load", lambda: (wide, panel, ext))
    monkeypatch.setattr(candidate, "features", lambda w, e, p, path, **k: feats)
    rv.cmd_bases(SimpleNamespace(folds=[2020]))
    assert seen["X"] is feats
    assert len(pd.read_parquet(tmp_path / "bases" / "train_2020.parquet")) == tr.sum()


def emb_data(n_emb=8, nan=False, const=False):
    X_tr, y, r, fit, tail, X_va = mlp_data()
    rng = np.random.default_rng(6)
    e = pd.DataFrame(rng.normal(size=(500, n_emb)).astype("float32"), columns=[f"e{i}" for i in range(n_emb)])
    if const:
        e["e1"] = 2.0
    if nan:
        e.loc[3, "e2"] = np.nan
    return e.iloc[:400], X_tr, y, r, fit, tail, e.iloc[400:], X_va


EMB = {"model": "emb", "loss": "gamma", "emb.hidden": 8, "emb.epochs": 3, "emb.batch": 64, "emb.patience": 2}


@pytest.mark.parametrize("static", [[], ["a", "b"]])
@pytest.mark.parametrize("loss", ["gamma", "l2"])
def test_fit_emb_positive_finite_and_deterministic(static, loss):
    S_tr, X_tr, y, r, fit, tail, S_va, X_va = emb_data(nan=True, const=True)
    cfg = candidate.merge(candidate.CONFIG, EMB | {"loss": loss, "emb.static": static})
    f, ft, info = candidate.fit_emb(S_tr, X_tr, y, r, fit, tail, S_va, X_va, cfg, 0)
    g, gt, _ = candidate.fit_emb(S_tr, X_tr, y, r, fit, tail, S_va, X_va, cfg, 0)
    h, _, _ = candidate.fit_emb(S_tr, X_tr, y, r, fit, tail, S_va, X_va, cfg, 1)
    assert f.shape == (100,) and ft.shape == (tail.sum(),)
    assert np.isfinite(f).all() and (f > 0).all() and np.isfinite(ft).all() and (ft > 0).all()
    assert np.array_equal(f, g) and np.array_equal(ft, gt) and not np.allclose(f, h)
    assert info["dim"] == 8 and info["loss"] == loss and 1 <= info["epochs"] <= 3


def test_fit_emb_static_columns_change_the_forecast_and_must_exist():
    S_tr, X_tr, y, r, fit, tail, S_va, X_va = emb_data()
    cfg = candidate.merge(candidate.CONFIG, EMB)
    f, _, _ = candidate.fit_emb(S_tr, X_tr, y, r, fit, tail, S_va, X_va, cfg, 0)
    g, _, _ = candidate.fit_emb(S_tr, X_tr, y, r, fit, tail, S_va, X_va, candidate.merge(cfg, {"emb.static": ["a"]}), 0)
    assert not np.allclose(f, g)
    with pytest.raises(ValueError, match="nope"):
        candidate.fit_emb(S_tr, X_tr, y, r, fit, tail, S_va, X_va, candidate.merge(cfg, {"emb.static": ["nope"]}), 0)


def test_fit_emb_is_invariant_to_an_affine_rescale_of_the_embeddings():
    S_tr, X_tr, y, r, fit, tail, S_va, X_va = emb_data()
    cfg = candidate.merge(candidate.CONFIG, EMB)
    f, ft, _ = candidate.fit_emb(S_tr, X_tr, y, r, fit, tail, S_va, X_va, cfg, 0)
    g, gt, _ = candidate.fit_emb(S_tr * 7 + 3, X_tr, y, r, fit, tail, S_va * 7 + 3, X_va, cfg, 0)
    assert g == pytest.approx(f, rel=1e-3) and gt == pytest.approx(ft, rel=1e-3)


def test_fit_predict_dispatches_emb_and_needs_both_frames():
    S_tr, X_tr, y, r, fit, tail, S_va, X_va = emb_data()
    cfg = candidate.merge(candidate.CONFIG, EMB)
    dates = pd.date_range("2018-01-02", periods=400, freq="B")
    f, info = candidate.fit_predict(X_tr, y, r, dates, X_va, cfg, 0, S_tr=S_tr, S_va=S_va)
    fit_, tail_ = harness.inner_split(dates, dates)
    g, gt, ginfo = candidate.fit_emb(S_tr, X_tr, y, r, fit_, tail_, S_va, X_va, cfg, 0)
    assert np.array_equal(f, g) and info == ginfo
    for kw in [{}, {"S_tr": S_tr}, {"S_va": S_va}]:
        with pytest.raises(ValueError, match="emb needs S_tr and S_va"):
            candidate.fit_predict(X_tr, y, r, dates, X_va, cfg, 0, **kw)


def test_train_net_is_shared_and_mlp_numbers_are_unchanged():
    X_tr, y, r, fit, tail, X_va = mlp_data()
    want = {
        "l2": ([0.0011006204488047892, 0.0011058380735529654, 0.0010469976778124974], 1),
        "gamma": ([0.0008904937526943083, 0.0010626042888033755, 0.001192111587777571], 5)
    }
    for loss, (head, epochs) in want.items():
        cfg = candidate.merge(candidate.CONFIG, {"loss": loss, "mlp.hidden": 8, "mlp.epochs": 5, "mlp.lr": 1e-2, "mlp.batch": 64, "mlp.patience": 5})
        f, ft, info = candidate.fit_mlp(X_tr, y, r, fit, tail, X_va, cfg, 4)
        assert f[:3] == pytest.approx(head, rel=1e-9) and info == {"epochs": epochs, "loss": loss}
    assert candidate.CONFIG["emb"] == {"cache": "chronos2_emb_lpk1_c512", "hidden": 64, "epochs": 100, "lr": 1e-3, "batch": 2048, "patience": 10, "static": []}


def test_child_loads_the_emb_cache_through_the_shared_path(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    e = pd.DataFrame(np.random.default_rng(7).normal(size=(len(panel), 8)), index=panel.index, columns=[f"e{i}" for i in range(8)]).astype("float16")
    seen, cfg, panel = child_run(rv, tmp_path, monkeypatch, toy, feats, {"model": "emb", "emb.cache": "toyemb"}, {"toyemb": e.iloc[::-1]})
    (year, tr, va), = harness.folds(panel)
    assert set(seen["kw"]) == {"base_va", "base_tr", "tk_tr", "tk_va", "S_tr", "S_va"}
    assert seen["kw"]["S_tr"].dtypes.eq("float32").all()
    pd.testing.assert_frame_equal(seen["kw"]["S_va"], e.astype("float32")[va])
    assert json.loads((tmp_path / "trials" / "c1" / "metrics.json").read_text())["info"]["2020"] == {"epochs": 1, "cache_sha": "cd" * 6}


def test_child_emb_missing_rows_raise(rv, tmp_path, monkeypatch, toy, feats):
    wide, ext, panel = toy
    e = pd.DataFrame(1.0, index=panel.index, columns=["e0", "e1"]).astype("float16")
    with pytest.raises(ValueError, match="4 panel rows missing from toyemb.parquet"):
        child_run(rv, tmp_path, monkeypatch, toy, feats, {"model": "emb", "emb.cache": "toyemb"}, {"toyemb": e.iloc[4:]})


def test_static_all_uses_every_feature_column():
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert candidate.static_cols(X, "all") == ["a", "b"]
    assert candidate.static_cols(X, ["b"]) == ["b"]
    assert candidate.static_cols(X, []) == []
