import hashlib
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from test_volrisk_confirmation import DEV, HOLD, SCRIPTS, TRIO, Stop, env, load, ready, src, toy
from volrisk import candidate, harness

FOOTER = "Registered diagnostic on the spent 2022 axes under D17, no selection step, not a pass or fail test, cannot change the confirmed claim. Rows overlap in time and share market dates."
MODELS = ["u030", "u009", "u030_noer", "u009_noer", "har_cal", "garch", "har_pooled"]
PAIRS = ["u030 vs har_cal", "u009 vs har_cal", "har_cal vs garch", "har_cal vs har_pooled", "u030_noer vs u030", "u009_noer vs u009", "u030_noer vs har_cal", "u030_noer vs garch", "u009_noer vs garch"]


@pytest.fixture
def diag(env, monkeypatch):
    d = load("score_diagnostics", "score_diagnostics.py")
    monkeypatch.setattr(d.sc, "root", env[2])
    monkeypatch.setattr(d.sc, "git", env[1].git)
    return d


def fake_results(root):
    conf = root / "runs" / "volrisk" / "confirmation"
    conf.mkdir(parents=True)
    shas = {}
    for a in ("dev50", "holdout"):
        f = f"forecasts_{a}_2022.parquet"
        (conf / f).write_text("x")
        shas[f] = hashlib.sha256(b"x").hexdigest()
    (conf / "results.json").write_text(json.dumps({"forecasts_sha256": shas}))
    frozen = root / "runs" / "volrisk" / "frozen"
    frozen.mkdir(parents=True)
    for n in ("u030", "u009"):
        (frozen / f"config_{n}.json").write_text(json.dumps(candidate.CONFIG))
    return conf


def refused(d, msg):
    with pytest.raises(SystemExit) as e:
        d.main()
    assert e.value.code == msg


def no_load(monkeypatch, d):
    def boom(*a, **k):
        raise AssertionError("loaded before the guards passed")

    monkeypatch.setattr(d.sc.harness, "load_wide", boom)


def test_dirty_tree(env, diag, monkeypatch):
    fake_results(env[2])
    env[3]["dirty"] = " M volrisk/candidate.py"
    no_load(monkeypatch, diag)
    refused(diag, "dirty tree")
    assert not (env[2] / "runs" / "volrisk" / "diagnostics").exists()


def test_no_confirmation_results(env, diag, monkeypatch):
    no_load(monkeypatch, diag)
    refused(diag, "no confirmation results")
    assert not (env[2] / "runs" / "volrisk" / "diagnostics").exists()


def test_diagnostics_already_run(env, diag, monkeypatch):
    fake_results(env[2])
    out = env[2] / "runs" / "volrisk" / "diagnostics"
    out.mkdir(parents=True)
    (out / "started").write_text("old")
    no_load(monkeypatch, diag)
    refused(diag, "diagnostics already run")
    assert [p.name for p in out.iterdir()] == ["started"] and (out / "started").read_text() == "old"


def test_altered_confirmation_forecasts_refuse(env, diag, monkeypatch):
    conf = fake_results(env[2])
    (conf / "forecasts_holdout_2022.parquet").write_text("tampered")
    no_load(monkeypatch, diag)
    refused(diag, "saved confirmation forecasts do not match results.json")
    assert not (env[2] / "runs" / "volrisk" / "diagnostics").exists()


def test_other_horizon_refuses(env, diag, monkeypatch):
    fake_results(env[2])
    monkeypatch.setattr(harness, "H", 22)
    refused(diag, "diagnostics are registered for the five-session horizon")


def test_marker_is_written_before_any_load(env, diag, monkeypatch):
    fake_results(env[2])
    out = env[2] / "runs" / "volrisk" / "diagnostics"
    seen = []

    def spy(*a, **k):
        seen.append(((out / "started").read_text().splitlines()[1], harness.confirmation_enabled(), [p.name for p in out.iterdir()]))
        raise Stop

    monkeypatch.setattr(diag.sc.harness, "load_wide", spy)
    with pytest.raises(Stop):
        diag.main()
    assert seen == [("head=" + "a" * 40, True, ["started"])]
    refused(diag, "diagnostics already run")


def test_script_refuses_arguments(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPTS / "score_diagnostics.py"), "extra"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode != 0 and "no arguments accepted" in p.stderr


def test_cal_design_columns_and_buckets(diag):
    since = [0, 5, 6, 21, 22, 42, 43, 63, 64, 130]
    n = len(since)
    idx = pd.MultiIndex.from_product([pd.date_range("2020-01-01", periods=n), ["AAA"]], names=["date", "ticker"])
    panel = pd.DataFrame({"y": 0.0, "rv_fwd": 1.0}, index=idx)
    X = pd.DataFrame({"lrv1": 1.0, "lrv5": 2.0, "lrv22": 3.0, "lvix": 4.0, "er5_est": 1.0, "since_er": since}, index=idx)
    x = diag.cal_design(panel, X)
    assert x.shape == (n, 1 + 5 + 4)
    assert (x[:, 0] == 1).all() and (x[:, 1:6] == [1, 2, 3, 4, 1]).all()
    want = np.zeros((n, 4))
    for i, b in enumerate([0, 0, 1, 1, 2, 2, 3, 3, -1, -1]):
        if b >= 0:
            want[i, b] = 1
    assert (x[:, 6:] == want).all()


def test_har_cal_recovers_an_exactly_linear_target(diag):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=80)
    idx = pd.MultiIndex.from_product([dates, ["AAA", "BBB", "CCC"]], names=["date", "ticker"])
    n = len(idx)
    X = pd.DataFrame({"lrv1": rng.normal(size=n), "lrv5": rng.normal(size=n), "lrv22": rng.normal(size=n), "lvix": rng.normal(size=n), "er5_est": rng.integers(0, 2, n).astype(float), "since_er": rng.integers(0, 130, n)}, index=idx)
    panel = pd.DataFrame({"y": 0.0, "rv_fwd": 0.0}, index=idx)
    x = diag.cal_design(panel, X)
    beta = rng.normal(size=x.shape[1]) * 0.3
    y = x @ beta
    panel["y"] = y
    panel["rv_fwd"] = np.exp(y) - harness.EPS
    train = np.asarray(idx.get_level_values("date") < dates[60])
    f = diag.har_cal(panel, X, train, ~train)
    np.testing.assert_allclose(f, np.exp(y[~train]), rtol=1e-8)


def test_end_to_end_on_toy_universes(toy, diag, monkeypatch, capsys):
    fz, sc, root, state = toy
    ready(toy, TRIO)
    sc.main()
    conf = root / "runs" / "volrisk" / "confirmation"
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in conf.iterdir()}
    fits = []
    cal = []
    orig_fit = candidate.fit_predict
    orig_cal = diag.har_cal

    def spy(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=None, base_tr=None):
        fits.append({"cols": list(X_tr.columns), "base": cfg["base"], "n_va": len(X_va), "tickers": set(base_va.index.get_level_values("ticker"))})
        return orig_fit(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=base_va, base_tr=base_tr)

    def spy_cal(panel, X, train, val):
        cal.append((set(panel.index.get_level_values("ticker")[train]), panel["tend"].to_numpy()[train].max() < pd.Timestamp(harness.DEV_END), set(panel.index.get_level_values("ticker")[val])))
        return orig_cal(panel, X, train, val)

    monkeypatch.setattr(candidate, "fit_predict", spy)
    monkeypatch.setattr(diag, "har_cal", spy_cal)
    capsys.readouterr()
    diag.main()
    out = capsys.readouterr().out
    od = root / "runs" / "volrisk" / "diagnostics"

    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in conf.iterdir()} == before
    assert len(fits) == 4
    for f in fits:
        assert f["base"] == "har_pooled" or f["base"] is None
        assert not {"since_er", "to_er_est", "er5_est"} & set(f["cols"])
    assert cal == [(set(DEV), True, set(DEV)), (set(HOLD), True, set(HOLD))]
    started = (od / "started").read_text().splitlines()
    assert started[1] == "head=" + "a" * 40

    res = json.loads((od / "results.json").read_text())
    assert set(res["axes"]) == {"dev50", "holdout"}
    for ax in ("dev50", "holdout"):
        assert set(res["axes"][ax]) == set(PAIRS)
        for rows in res["axes"][ax].values():
            assert [r["fold"] for r in rows] == ["2022", "2023", "pooled"]
            assert np.isfinite(rows[-1]["qlike"])
        assert set(res["pooled_qlike"][ax]) == set(MODELS)
        df = pd.read_parquet(od / f"forecasts_{ax}.parquet")
        assert list(df.columns) == ["rv_fwd"] + MODELS
        assert np.isfinite(df.to_numpy()).all() and (df.to_numpy() > 0).all()
        saved = pd.read_parquet(conf / f"forecasts_{ax}_2022.parquet")
        assert df.index.equals(saved.index)
        for m, c in [("u030", "cand_u030"), ("u009", "cand_u009"), ("garch", "garch"), ("har_pooled", "har_pooled")]:
            np.testing.assert_array_equal(df[m].to_numpy(), saved[c].to_numpy())
        assert res["forecasts_sha256"][f"forecasts_{ax}.parquet"] == hashlib.sha256((od / f"forecasts_{ax}.parquet").read_bytes()).hexdigest()

    md = (od / "tables.md").read_text()
    assert out.strip().endswith(md.strip())
    assert md.count(FOOTER) == 18 and "across" not in md

    lines = (root / "DONOTCOMMIT" / "trials.tsv").read_text().splitlines()
    assert len(lines) == 2
    row = lines[1].split("\t")
    assert len(row) == len(lines[0].split("\t")) == 11
    assert row[0] == "diag_calendar_2022" and row[9] == "diagnostic" and row[5] == "NA" and row[6] == "NA"
    assert re.search(r"dev50\.u030=\d\.\d+,dev50\.u009=", row[4]) and "holdout.har_cal=" in row[4]
    assert row[10] == f"head={'a' * 40} results_sha256={hashlib.sha256((od / 'results.json').read_bytes()).hexdigest()}"

    refused(diag, "diagnostics already run")
