import hashlib
import importlib.util
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from surprise.candidate import DEFAULTS, MODELS

spec = importlib.util.spec_from_file_location("run_surprise", Path(__file__).resolve().parents[1] / "scripts" / "run_surprise.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def toy(n=400, k=4, seed=0):
    rng = np.random.default_rng(seed)
    ar = rng.normal(size=(n, 8))
    fin = rng.normal(size=(n, 8, k))
    fin[rng.random(fin.shape) < 0.2] = np.nan
    fin[:, 0, 0] = np.nan
    y = 0.6 * ar[:, -1] + 0.3 * ar[:, -2] + 0.3 * rng.normal(size=n)
    meta = pd.DataFrame({"origin": pd.date_range("2010-01-01", periods=n)})
    return ar, fin, meta, y


def run(name, cfg=None, seed=0):
    ar, fin, meta, y = toy()
    tr, te = np.arange(300), np.arange(300, 400)
    pred = MODELS[name](ar[tr], fin[tr], meta.iloc[tr], y[tr], cfg or {}, seed)
    return pred, pred(ar[te], fin[te], meta.iloc[te]), y[te]


@pytest.mark.parametrize("name", list(MODELS))
def test_trains_fast_and_beats_zero(name):
    t = time.time()
    _, p, y = run(name)
    assert time.time() - t < 30
    assert p.shape == y.shape
    assert np.isfinite(p).all()
    assert np.mean((p - y) ** 2) < np.mean(y ** 2)


@pytest.mark.parametrize("name", list(MODELS))
def test_extreme_feature_at_predict_is_winsorized(name):
    ar, fin, meta, y = toy()
    pred = MODELS[name](ar[:300], fin[:300], meta.iloc[:300], y[:300], {}, 0)
    big = fin[300:].copy()
    big[0, 7, 1] = 1e6
    p0 = pred(ar[300:], fin[300:], meta.iloc[300:])
    p1 = pred(ar[300:], big, meta.iloc[300:])
    assert abs(p1[0] - p0[0]) < 1.0
    np.testing.assert_allclose(p1[1:], p0[1:], atol=1e-5)


@pytest.mark.parametrize("name", ["mlp", "tsmixer", "tsmixer_text"])
def test_deterministic_given_seed(name):
    assert np.array_equal(run(name, seed=3)[1], run(name, seed=3)[1])
    assert not np.array_equal(run(name, seed=3)[1], run(name, seed=4)[1])


def test_override_changes_param_count():
    def count(name, cfg):
        return sum(p.numel() for p in run(name, {**cfg, "epochs": 1})[0].net.parameters())

    assert count("mlp", {"hidden": [16]}) != count("mlp", {})
    assert count("tsmixer", {"blocks": 1}) != count("tsmixer", {})
    assert count("tsmixer", {"hidden": 8}) != count("tsmixer", {})


def test_defaults_cover_models():
    assert set(DEFAULTS) == set(MODELS) == {"mlp", "tsmixer", "ridge_text", "meta_only", "tsmixer_text"}


def test_ledger_row_writer(tmp_path):
    path = tmp_path / "sub" / "trials.tsv"
    rs.append_row(path, {"trial": "a", "hypothesis": "x\ty\nz", "seed": 1, "pooled": {"mse": 0.5, "n": 3}, "per_fold": [{"fold": "val"}], "status": "ok"})
    rs.append_row(path, {"trial": "b", "status": "crash", "note": "watchdog"})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[0].split("\t") == rs.COLS
    first = dict(zip(rs.COLS, lines[1].split("\t")))
    assert first["hypothesis"] == "x y z"
    assert first["pooled"] == '{"mse":0.5,"n":3}'
    assert first["interval"] == ""
    assert all(len(line.split("\t")) == len(rs.COLS) for line in lines)
    assert lines[2].split("\t")[rs.COLS.index("status")] == "crash"


def test_config_hash_and_file_hash(tmp_path):
    a = rs.config_hash("mlp", {"lr": 0.1, "hidden": [4]}, "core", "paper", "paper")
    assert a == rs.config_hash("mlp", {"hidden": [4], "lr": 0.1}, "core", "paper", "paper")
    assert re.fullmatch(r"[0-9a-f]{16}", a)
    assert a != rs.config_hash("mlp", {"lr": 0.2, "hidden": [4]}, "core", "paper", "paper")
    assert a != rs.config_hash("mlp", {"lr": 0.1, "hidden": [4]}, "core", "post_release", "paper")
    f = tmp_path / "x.npz"
    f.write_bytes(b"abc" * 1000)
    assert rs.file_hash(f) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_code_hash_and_cfg_loading(tmp_path):
    assert re.fullmatch(r"([0-9a-f]{12}(\+dirty)?|unknown)", rs.code_hash())
    assert rs.code_hash(tmp_path) == "unknown"
    f = tmp_path / "c.json"
    f.write_text('{"lr": 0.5}', encoding="utf-8")
    assert rs.load_cfg(str(f)) == {"lr": 0.5}
    assert rs.load_cfg('{"hidden": [8]}') == {"hidden": [8]}
    assert rs.load_cfg("") == {}
