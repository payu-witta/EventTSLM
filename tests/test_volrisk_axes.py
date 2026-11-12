import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from pipeline.data import sessions
from test_volrisk import sim_close, toy_long
from test_volrisk_confirmation import BASED, CFG, DEV, GAMMA, HEAD, HOLD, SCRIPTS, VFILES, Stop, env, events, lay, load, put, src, tiny_prices, toy
from test_volrisk_tsfm import tiny_exaone
from volrisk import axes, candidate, gpulock, harness, tsfm

FRESH = ["FFF", "GGG", "KKK"]
COMP = ["u009", "u030"]
BASEC = harness.COLS + ["har_cal", "har_range"]
TSFM = candidate.merge(CFG, {"groups.tsfm": True, "groups.tsfm_mkt": True})
EMB = candidate.merge(CFG, {"model": "emb", "loss": "gamma", "emb.cache": "chronos2_emb_lpk1_c512", "emb.hidden": 4, "emb.epochs": 3, "emb.patience": 2, "emb.static": ["lrv1", "lrv5"]})
EXA = candidate.merge(CFG, {"model": "tsfm", "tsfm.cache": "exaone_lpk1_c64"})
FILES = VFILES + ["volrisk/axes.py", "scripts/run_vol.py", "scripts/cache_tsfm.py", "scripts/report_calm.py", "scripts/score_fresh.py", "data/prices/raw.parquet", "data/prices/fresh/raw.parquet", "data/prices/external/vix.parquet", "data/prices/external/gspc.parquet", "data/events/events.parquet", "data/events/fresh_events.parquet"]
CH = ("chronos2", "cpu")
EX = ("exaone", "cpu")
EMB_KEYS = ["dev/chronos2_emb_lpk1_c512", "dev/chronos2_emblast_lpk1_c512"]
RAND_KEYS = ["dev/chronos2rand_emb_lpk1_c512", "dev/chronos2rand_emblast_lpk1_c512"]
D04 = "development read on exposed tickers, not a confirmation"
FRESH_FOOTER = "fresh universe, new-company transfer on shared historical dates, not a new calendar regime"


class Fan:
    quantiles = [0.1, 0.5, 0.9]

    def __init__(self, held):
        self.held = held

    def predict(self, contexts, prediction_length, batch_size):
        self.held.append(gpulock.LOCK.exists())
        out = []
        for c in contexts:
            q = c[-1] + np.array([-0.5, 0.0, 0.5])[:, None] + 0.02 * np.arange(prediction_length)[None, :]
            out.append(torch.tensor(q[None], dtype=torch.float32))
        return out

    def embed(self, inputs, batch_size):
        n = -(-max(len(c) for c in inputs) // 16)
        out = []
        for c in inputs:
            tok = np.nan_to_num(c[-1]) + 0.1 * np.arange(n + 2)[:, None] * (1 + np.arange(4)[None, :])
            out.append(torch.tensor(tok, dtype=torch.float32)[None])
        return out, None


@pytest.fixture(scope="module")
def fsrc(tmp_path_factory):
    d = tmp_path_factory.mktemp("fsrc")
    put(d / "data" / "prices" / "fresh" / "raw.parquet", toy_long(sim_close(sessions("2014-01-02", "2024-01-12"), FRESH, seed=7)))
    ev = events(FRESH)
    ev = ev[(ev["ticker"] == "FFF") | ((ev["ticker"] == "GGG") & (ev["accepted_et"] >= "2016-01-01"))]
    put(d / "data" / "events" / "fresh_events.parquet", ev.reset_index(drop=True))
    return d


@pytest.fixture
def ax(toy, fsrc, monkeypatch):
    fz, sc, root, state = toy
    shutil.copytree(fsrc / "data" / "prices" / "fresh", root / "data" / "prices" / "fresh")
    shutil.copy(fsrc / "data" / "events" / "fresh_events.parquet", root / "data" / "events" / "fresh_events.parquet")
    for f in ["cache_tsfm.py", "report_calm.py"]:
        shutil.copy(SCRIPTS / f, root / "scripts" / f)
    lay(root, {})
    da = load("score_diag_axes", "score_diag_axes.py")
    sf = load("score_fresh", "score_fresh.py")
    for m in (da, sf):
        monkeypatch.setattr(m, "root", root)
    monkeypatch.setattr(axes, "git", lambda r, *a: sc.git(*a))
    monkeypatch.setattr(gpulock, "LOCK", root / "gpu.lock")
    monkeypatch.setattr(gpulock, "LEDGER", root / "gpu_ledger.tsv")
    for k, v in [("VOLRISK_FRESH_CONFIRMATION", "0"), ("VOLRISK_DEVICE", "cpu"), ("CUDA_VISIBLE_DEVICES", "")]:
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("VOLRISK_FRESH_CONFIRMATION")
    return SimpleNamespace(da=da, sf=sf, sc=sc, root=root, state=state)


@pytest.fixture
def stub(monkeypatch):
    s = SimpleNamespace(calls=[], held=[])

    def chronos(device):
        s.calls.append(("chronos2", device))
        return Fan(s.held)

    def rand(device, seed):
        s.calls.append(("rand", seed))
        return Fan(s.held)

    def exaone(device):
        s.calls.append(("exaone", device))
        return tiny_exaone()

    monkeypatch.setattr(tsfm, "load_chronos2", chronos)
    monkeypatch.setattr(tsfm, "random_chronos2", rand)
    monkeypatch.setattr(tsfm, "load_exaone", exaone)
    return s


@pytest.fixture
def fits(monkeypatch):
    seen = []
    real = candidate.fit_predict

    def spy(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, **k):
        seen.append({"cfg": cfg, "cols": list(X_tr.columns), "tr": X_tr.index, "va": X_va.index, "k": k})
        return real(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, **k)

    monkeypatch.setattr(candidate, "fit_predict", spy)
    return seen


@pytest.fixture
def reads(ax, monkeypatch):
    seen = []
    real = pd.read_parquet
    lock = ax.root / "runs" / "volrisk" / "fresh_confirmation" / "lock"

    def rec(path, *a, **k):
        seen.append((Path(path).relative_to(ax.root).as_posix(), k.get("columns"), lock.exists()))
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", rec)
    return seen


@pytest.fixture
def uni(ax):
    return axes.load_universe("dev", ax.root)


def legacy(cfg):
    c = json.loads(json.dumps(cfg))
    for k in ("cal", "tsfm", "emb"):
        del c[k]
    for g in ("tsfm", "tsfm_mkt"):
        del c["groups"][g]
    return c


def put_cfg(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def chash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def setup_diag(root, trials, comps=None):
    for n, c in (comps or {"u009": GAMMA, "u030": BASED}).items():
        put_cfg(root / "runs" / "volrisk" / "frozen" / f"config_{n}.json", legacy(c))
    for n, c in trials.items():
        put_cfg(root / "runs" / "volrisk" / "trials" / n / "config.json", c)


def run_diag(ax, trials, name="d1", device="cpu"):
    ax.da.main(["--name", name, "--trials", *trials, "--hypothesis", "diag test", "--device", device])


def exits(fn, *a):
    with pytest.raises(SystemExit) as e:
        fn(*a)
    return e.value.code


def no_load(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("loaded before the guards passed")

    for n in ("load_wide", "load_fresh", "load_holdout"):
        monkeypatch.setattr(harness, n, boom)


def labels(trials):
    return {f"{m} vs {r}" for m in COMP + trials for r in axes.REFS if r != m} | {f"{b} vs har_pooled" for b in BASEC if b != "har_pooled"} | {"har_pooled"}


def test_diag_refuses_dirty_tree(ax, monkeypatch):
    setup_diag(ax.root, {"t_lgb": CFG})
    ax.state["dirty"] = " M volrisk/candidate.py"
    no_load(monkeypatch)
    assert exits(run_diag, ax, ["t_lgb"]) == "dirty tree"
    assert not (ax.root / "runs" / "volrisk" / "diag_axes").exists()


def test_diag_refuses_existing_folder(ax, monkeypatch):
    setup_diag(ax.root, {"t_lgb": CFG})
    out = ax.root / "runs" / "volrisk" / "diag_axes" / "d1"
    out.mkdir(parents=True)
    (out / "started").write_text("old")
    no_load(monkeypatch)
    assert exits(run_diag, ax, ["t_lgb"]) == "diag axes run already exists"
    assert [p.name for p in out.iterdir()] == ["started"] and (out / "started").read_text() == "old"


@pytest.mark.parametrize("name,trials,msg", [("../confirmation", ["t_lgb"], "bad name"), ("d1", ["../x"], "bad name"), ("d1", ["t_lgb", "t_lgb"], "duplicate or comparator trial names"), ("d1", ["u009"], "duplicate or comparator trial names"), ("d1", ["nope"], "missing configs: runs/volrisk/trials/nope/config.json")])
def test_diag_refuses_bad_names_and_missing_configs(ax, monkeypatch, name, trials, msg):
    setup_diag(ax.root, {"t_lgb": CFG})
    no_load(monkeypatch)
    assert exits(run_diag, ax, trials, name) == msg
    assert not (ax.root / "runs" / "volrisk" / "diag_axes").exists()
    assert not (ax.root / "runs" / "volrisk" / "confirmation").exists()


@pytest.mark.parametrize("over,msg", [({"extras.ticker_id": True}, "t_x uses ticker identity"), ({"model": "resid_lgb"}, "t_x uses ticker identity"), ({"model": "gru"}, "t_x is a gru, not supported"), ({"model": "tsfm", "tsfm.cache": "chronos2_lpk1_c512_n1000"}, "t_x needs cache chronos2_lpk1_c512_n1000, which cannot be built")])
def test_diag_refuses_unsupported_configs(ax, monkeypatch, over, msg):
    setup_diag(ax.root, {"t_x": candidate.merge(CFG, over)})
    no_load(monkeypatch)
    assert exits(run_diag, ax, ["t_x"]) == msg
    assert not (ax.root / "runs" / "volrisk" / "diag_axes").exists()


def test_diag_refuses_other_horizon(ax, monkeypatch):
    setup_diag(ax.root, {"t_lgb": CFG})
    monkeypatch.setattr(harness, "H", 22)
    assert exits(run_diag, ax, ["t_lgb"]) == "diag axes are registered for the five-session horizon"


def test_diag_refuses_a_held_gpu_lock(ax, monkeypatch):
    setup_diag(ax.root, {"t_lgb": CFG})
    gpulock.LOCK.write_text("Someone\n")
    no_load(monkeypatch)
    assert exits(run_diag, ax, ["t_lgb"], "d1", "cuda") == "gpu lock held"
    assert not (ax.root / "runs" / "volrisk" / "diag_axes").exists()


def test_diag_marker_is_written_before_any_load(ax, monkeypatch):
    setup_diag(ax.root, {"t_lgb": CFG})
    out = ax.root / "runs" / "volrisk" / "diag_axes" / "d1"
    seen = []

    def spy(*a, **k):
        seen.append(((out / "started").read_text().splitlines()[1], harness.confirmation_enabled(), [p.name for p in out.iterdir()]))
        raise Stop

    monkeypatch.setattr(harness, "load_wide", spy)
    with pytest.raises(Stop):
        run_diag(ax, ["t_lgb"])
    assert seen == [("head=" + HEAD, True, ["started"])]
    assert exits(run_diag, ax, ["t_lgb"]) == "diag axes run already exists"


def test_diag_end_to_end_three_axes(ax, stub, fits, reads, monkeypatch, capsys):
    root = ax.root
    setup_diag(root, {"t_tsfm": TSFM, "t_lgb": CFG})
    monkeypatch.setattr(harness, "load_fresh", lambda *a, **k: pytest.fail("fresh loader touched"))
    capsys.readouterr()
    run_diag(ax, ["t_tsfm", "t_lgb"])
    printed = capsys.readouterr().out
    od = root / "runs" / "volrisk" / "diag_axes" / "d1"
    res = json.loads((od / "results.json").read_text())
    trials = ["t_tsfm", "t_lgb"]

    assert not any("fresh" in p for p, _, _ in reads)
    assert not (root / "DONOTCOMMIT" / "fresh_reads.log").exists() and "VOLRISK_FRESH_CONFIRMATION" not in os.environ
    assert not (root / "runs" / "volrisk" / "confirmation").exists()
    assert (od / "started").read_text().splitlines()[1] == "head=" + HEAD
    assert res["name"] == "d1" and res["head"] == HEAD and res["horizon"] == 5 and res["trials"] == trials and res["comparators"] == COMP
    assert res["config_hashes"] == {"u009": chash(legacy(GAMMA)), "u030": chash(legacy(BASED)), "t_tsfm": chash(TSFM), "t_lgb": chash(CFG)}
    assert res["tickers"] == {"holdout_folds": 2, "dev50_2022": 3, "holdout_2022": 2}
    assert res["origins"]["dev50_2022"][0] == "2022-01-03" and res["origins"]["holdout_folds"][0] >= "2017-01-01"

    want = {"dev/chronos2_lpk1_c512", "holdout/chronos2_lpk1_c512", "market/chronos2_mkt_c512", "market/chronos2_vix_c512"}
    assert set(res["cache_sha256"]) == want and len(stub.calls) == 4
    for k, v in res["cache_sha256"].items():
        assert v == hashlib.sha256((od / "tsfm" / (k.replace("/", "_") + ".parquet")).read_bytes()).hexdigest()

    years = {"holdout_folds": ["2017", "2018", "2019", "2020", "2021", "pooled"], "dev50_2022": ["2022", "2023", "pooled"], "holdout_2022": ["2022", "2023", "pooled"]}
    for a, folds in years.items():
        assert set(res["axes"][a]) == labels(trials)
        for rows in res["axes"][a].values():
            assert [r["fold"] for r in rows] == folds
        assert np.isfinite(res["axes"][a]["t_tsfm vs u009"][-1]["qlike"])
        fn = f"forecasts_{a}.parquet"
        df = pd.read_parquet(od / fn)
        assert list(df.columns) == ["rv_fwd", "cand_u009", "cand_u030", "cand_t_tsfm", "cand_t_lgb"] + BASEC
        assert np.isfinite(df.to_numpy()).all() and (df.to_numpy() > 0).all()
        assert res["forecasts_sha256"][fn] == hashlib.sha256((od / fn).read_bytes()).hexdigest()
    assert list(res["amendment1"]) == ["holdout_folds"]
    am = res["amendment1"]["holdout_folds"]
    assert list(am) == trials + ["u009", "u030", "har_cal"]
    assert am["u009"]["calm_vs_ref"]["rel_pct"] == 0 and all(a["shortlist"] in ("yes", "no") for a in am.values())

    assert len(fits) == 28
    for j in range(7):
        for c, n in enumerate(COMP + trials):
            f = fits[4 * j + c]
            tr_dates = f["tr"].get_level_values("date")
            va_dates = f["va"].get_level_values("date")
            assert set(f["tr"].get_level_values("ticker")) == set(DEV) and ("ltsfm_med" in f["cols"]) == (n == "t_tsfm")
            assert list(f["k"]["base_tr"].columns) == ["garch", "ewma", "har_pooled", "har_cal"] and len(f["k"]["base_tr"]) == len(f["tr"])
            assert len(f["k"]["base_va"]) == len(f["va"]) and set(f["k"]["tk_va"]) == set(f["va"].get_level_values("ticker"))
            if j < 5:
                assert set(va_dates.year) == {2017 + j} and tr_dates.max() < pd.Timestamp(2017 + j, 1, 1)
            else:
                assert va_dates.min() >= pd.Timestamp(harness.DEV_END) and tr_dates.max() < pd.Timestamp(harness.DEV_END)
            assert set(f["va"].get_level_values("ticker")) == set(DEV if j == 5 else HOLD)

    md = (od / "tables.md").read_text()
    assert printed.strip().endswith(md.split("\n\n", 1)[1].strip())
    assert md.count(D04) == 3 * len(labels(trials)) + 1 and "ref = u009, ref2 = har_cal" in md
    assert md.count("### calm folds, 2020 and five-fold pooled") == 1

    rows = [r.split("\t") for r in (root / "DONOTCOMMIT" / "trials.tsv").read_text().splitlines()]
    assert len(rows) == 3 and all(len(r) == 11 for r in rows)
    by = {r[0]: r for r in rows[1:]}
    assert list(by) == trials
    digest = hashlib.sha256((od / "results.json").read_bytes()).hexdigest()
    for n, r in by.items():
        assert r[1] == "diag test" and r[3] == chash(TSFM if n == "t_tsfm" else CFG) and r[8] == "0" and r[9] == "diagnostic"
        assert re.fullmatch(r"2017:\d\.\d+,2018:\d\.\d+,2019:\d\.\d+,2020:\d\.\d+,2021:\d\.\d+", r[4]) and re.fullmatch(r"\d\.\d+", r[5])
        assert r[10].startswith(f"head={HEAD} diag_axes=d1 vs_u009 calm=") and f"results_sha256={digest}" in r[10]
    assert all(f"{k}:{v[:12]}" in by["t_tsfm"][10] for k, v in res["cache_sha256"].items())
    assert "caches=" not in by["t_lgb"][10]
    assert exits(run_diag, ax, trials) == "diag axes run already exists"


def test_diag_matches_the_spent_scorer_on_the_axes_they_share(ax, monkeypatch):
    sc = ax.sc
    setup_diag(ax.root, {"t_lgb": CFG})
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "1")
    jobs, _ = sc.prepare()
    old = sc.score(jobs, {"u009": GAMMA, "u030": BASED})
    run_diag(ax, ["t_lgb"])
    od = ax.root / "runs" / "volrisk" / "diag_axes" / "d1"
    pairs = {"dev50_2022": old["dev50"]["2022"], "holdout_2022": old["holdout"]["2022"], "holdout_folds": pd.concat(old["holdout_folds"].values())}
    for a, theirs in pairs.items():
        mine = pd.read_parquet(od / f"forecasts_{a}.parquet")
        assert mine.index.equals(theirs.index)
        for c in ["rv_fwd", "cand_u009", "cand_u030"] + harness.COLS:
            np.testing.assert_allclose(mine[c].to_numpy(), theirs[c].to_numpy(), rtol=1e-9, err_msg=f"{a} {c}")


def test_diag_emb_and_exaone_models(ax, stub, fits, monkeypatch):
    setup_diag(ax.root, {"t_emb": EMB, "t_exa": EXA})
    run_diag(ax, ["t_emb", "t_exa"])
    res = json.loads((ax.root / "runs" / "volrisk" / "diag_axes" / "d1" / "results.json").read_text())
    want = {f"{k}/{n}" for k in ("dev", "holdout") for n in ("chronos2_emb_lpk1_c512", "chronos2_emblast_lpk1_c512", "exaone_lpk1_c64")}
    assert set(res["cache_sha256"]) == want
    assert sorted(stub.calls) == sorted([("chronos2", "cpu")] * 2 + [("exaone", "cpu")] * 2)
    for f in fits:
        if f["cfg"]["model"] in ("emb", "tsfm"):
            S_tr, S_va = f["k"]["S_tr"], f["k"]["S_va"]
            assert (S_tr.dtypes == np.float32).all() and len(S_tr) == len(f["tr"]) and len(S_va) == len(f["va"])
            assert S_tr.index.equals(f["tr"]) and S_va.index.equals(f["va"])
    assert {len(f["k"]["S_tr"].columns) for f in fits if f["cfg"]["model"] == "emb"} == {4}
    assert {len(f["k"]["S_tr"].columns) for f in fits if f["cfg"]["model"] == "tsfm"} == {15}


def test_comparator_configs_are_filled_from_the_current_defaults(ax):
    setup_diag(ax.root, {"t_lgb": CFG})
    rv = axes.load_script(ax.root, "run_vol")
    p = ax.root / "runs" / "volrisk" / "frozen" / "config_u009.json"
    assert "cal" not in json.loads(p.read_text())
    cfgs, hashes = axes.read_cfgs({"u009": p}, rv)
    assert cfgs["u009"] == GAMMA and hashes["u009"] == chash(legacy(GAMMA)) != chash(GAMMA)


@pytest.mark.parametrize("name,keys,call", [("chronos2_lpk1_c512", ["dev/chronos2_lpk1_c512"], CH), ("chronos2_lrv1_c512", ["dev/chronos2_lrv1_c512"], CH), ("chronos2_emb_lpk1_c512", EMB_KEYS, CH), ("chronos2_emblast_lpk1_c512", EMB_KEYS, CH), ("chronos2rand_emb_lpk1_c512", RAND_KEYS, ("rand", 0)), ("chronos2rand_emb_lpk1_c512_s1", [k + "_s1" for k in RAND_KEYS], ("rand", 1)), ("exaone_lpk1_c64", ["dev/exaone_lpk1_c64"], EX), ("exaone_emb_lpk1_c64", ["dev/exaone_emb_lpk1_c64", "dev/exaone_emblast_lpk1_c64"], EX)])
def test_cache_names_pick_the_backbone_and_the_series(uni, stub, tmp_path, name, keys, call):
    cfg = candidate.merge(CFG, {"model": "emb", "emb.cache": name}) if "emb" in name else candidate.merge(CFG, {"model": "tsfm", "tsfm.cache": name})
    have = {}
    frames = axes.backbone_features(cfg, uni, "cpu", tmp_path, have)
    assert sorted(have) == keys and stub.calls == [call]
    df = frames[name]
    assert df.index.equals(uni.panel.index) and np.isfinite(df.to_numpy(float)).all()
    assert (tmp_path / "tsfm" / (f"dev_{name}.parquet")).is_file()


def test_forecast_rows_follow_the_origin_day_and_markets_are_built_once(ax, uni, stub, tmp_path, monkeypatch):
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "1")
    cm = axes.load_script(ax.root, "cache_tsfm")
    have = {}
    f = axes.backbone_features(TSFM, uni, "cpu", tmp_path, have)
    pos = uni.panel["pos"].to_numpy()
    col = uni.wide["aclose"].columns.get_indexer(uni.panel.index.get_level_values("ticker"))
    vals = cm.series(uni.wide, "lpk1").to_numpy()
    np.testing.assert_array_equal(f["chronos2_lpk1_c512"]["q0.5_h1"].to_numpy(), vals[pos, col].astype(np.float32))
    dates = uni.panel.index.get_level_values("date")
    for name, series in [("chronos2_mkt_c512", "mkt"), ("chronos2_vix_c512", "vix")]:
        m = f[name]
        assert m.index.equals(dates.unique())
        want = cm.series(uni.wide, series).to_numpy()[uni.panel["pos"].groupby(level="date").first().to_numpy(), 0]
        np.testing.assert_array_equal(m["q0.5_h1"].to_numpy(), want.astype(np.float32))
    hold = axes.load_universe("holdout", ax.root, uni)
    n = len(stub.calls)
    g = axes.backbone_features(TSFM, hold, "cpu", tmp_path, have)
    assert len(stub.calls) == n + 1 and g["chronos2_mkt_c512"] is f["chronos2_mkt_c512"]
    assert sorted(have) == ["dev/chronos2_lpk1_c512", "holdout/chronos2_lpk1_c512", "market/chronos2_mkt_c512", "market/chronos2_vix_c512"]
    axes.backbone_features(TSFM, hold, "cpu", tmp_path, have)
    assert len(stub.calls) == n + 1


def test_cuda_caches_are_built_under_the_gpu_lock(uni, stub, tmp_path):
    axes.backbone_features(TSFM, uni, "cuda", tmp_path, {})
    assert stub.held and all(stub.held) and not gpulock.LOCK.exists()
    assert [c[1] for c in stub.calls] == ["cuda"] * 3
    rows = gpulock.LEDGER.read_text().splitlines()
    assert len(rows) == 2 and rows[1].split("\t")[3] == "axes caches dev"


def ready(root, trials=None, device="cpu"):
    trials = trials or {"t_lgb": CFG}
    setup_diag(root, {})
    for n, c in trials.items():
        put_cfg(root / "runs" / "volrisk" / "fresh_frozen" / f"config_{n}.json", c)
    for f in FILES:
        if not (root / f).exists():
            (root / f).write_text(f"dummy {f}\n")
    rels = FILES + [f"runs/volrisk/frozen/config_{n}.json" for n in COMP] + [f"runs/volrisk/fresh_frozen/config_{n}.json" for n in trials]
    meta = {"horizon": 5, "trials": list(trials), "device": device, "head": HEAD, "utc": "2026-11-02T00:00:00+00:00", "files": {r: axes.sha(root / r) for r in rels}}
    hashes(root).write_text(json.dumps(meta, indent=2) + "\n")
    authorize(root)


def hashes(root):
    return root / "runs" / "volrisk" / "fresh_frozen" / "hashes.json"


def authorize(root, text=None):
    pins = f"head={HEAD}\nhashes_sha256={hashlib.sha256(hashes(root).read_bytes()).hexdigest()}\n"
    p = root / "DONOTCOMMIT" / "fresh_authorized.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("The Lead authorizes the single fresh read.\n" + pins if text is None else text)


def conf_dir(root):
    return root / "runs" / "volrisk" / "fresh_confirmation"


def test_fresh_not_authorized_writes_nothing(ax, monkeypatch):
    ready(ax.root)
    (ax.root / "DONOTCOMMIT" / "fresh_authorized.txt").unlink()
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "not authorized"
    assert not conf_dir(ax.root).exists() and "VOLRISK_FRESH_CONFIRMATION" not in os.environ


def test_fresh_short_authorization(ax, monkeypatch):
    ready(ax.root)
    authorize(ax.root, "yes\n")
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "authorization text too short"
    assert not conf_dir(ax.root).exists()


@pytest.mark.parametrize("keep", ["head", "hashes"])
def test_fresh_authorization_must_pin_head_and_hashes(ax, monkeypatch, keep):
    ready(ax.root)
    pin = f"head={HEAD}\n" if keep == "head" else f"hashes_sha256={hashlib.sha256(hashes(ax.root).read_bytes()).hexdigest()}\n"
    authorize(ax.root, "The Lead authorizes the single read.\n" + pin)
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "authorization does not pin the freeze"
    assert not conf_dir(ax.root).exists()


def test_fresh_edited_hashes_are_caught_by_the_pin(ax, monkeypatch):
    ready(ax.root)
    meta = json.loads(hashes(ax.root).read_text())
    meta["trials"] = ["t_lgb", "t_other"]
    hashes(ax.root).write_text(json.dumps(meta, indent=2) + "\n")
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "authorization does not pin the freeze"


def test_fresh_head_mismatch(ax, monkeypatch):
    ready(ax.root)
    ax.state["head"] = "b" * 40
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "head mismatch"
    assert not conf_dir(ax.root).exists()


def test_fresh_dirty_tree(ax, monkeypatch):
    ready(ax.root)
    ax.state["dirty"] = "?? scripts/new.py"
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "dirty tree"
    assert not conf_dir(ax.root).exists()


def test_fresh_other_horizon(ax, monkeypatch):
    ready(ax.root)
    monkeypatch.setattr(harness, "H", 22)
    assert exits(ax.sf.main) == "fresh scoring is registered for the five-session horizon"


def test_fresh_horizon_mismatch_in_the_freeze(ax, monkeypatch):
    ready(ax.root)
    meta = json.loads(hashes(ax.root).read_text())
    meta["horizon"] = 22
    hashes(ax.root).write_text(json.dumps(meta, indent=2) + "\n")
    authorize(ax.root)
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "horizon mismatch"


@pytest.mark.parametrize("name", ["lock", "results.json"])
def test_fresh_already_read_writes_nothing(ax, monkeypatch, name):
    ready(ax.root)
    conf_dir(ax.root).mkdir(parents=True)
    (conf_dir(ax.root) / name).write_text("x")
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "fresh confirmation already read"
    assert [p.name for p in conf_dir(ax.root).iterdir()] == [name] and (conf_dir(ax.root) / name).read_text() == "x"
    assert "VOLRISK_FRESH_CONFIRMATION" not in os.environ


@pytest.mark.parametrize("victim", ["data/prices/fresh/raw.parquet", "data/events/fresh_events.parquet", "volrisk/candidate.py", "runs/volrisk/fresh_frozen/config_t_lgb.json", "runs/volrisk/frozen/config_u009.json"])
def test_fresh_hash_mismatch_refuses(ax, monkeypatch, victim):
    ready(ax.root)
    p = ax.root / victim
    p.write_bytes(p.read_bytes() + b"x")
    no_load(monkeypatch)
    code = exits(ax.sf.main)
    assert code.startswith("hash mismatch") and victim in code
    assert not conf_dir(ax.root).exists()


@pytest.mark.parametrize("edit,msg", [("trials", "frozen hashes lack trials or a device"), ("device", "frozen hashes lack trials or a device"), ("pin", "configs not frozen: runs/volrisk/frozen/config_u030.json")])
def test_fresh_incomplete_freeze_refuses_before_the_lock(ax, monkeypatch, edit, msg):
    ready(ax.root)
    meta = json.loads(hashes(ax.root).read_text())
    if edit == "trials":
        meta["trials"] = ["u009"]
    elif edit == "device":
        meta["device"] = "tpu"
    else:
        del meta["files"]["runs/volrisk/frozen/config_u030.json"]
    hashes(ax.root).write_text(json.dumps(meta, indent=2) + "\n")
    authorize(ax.root)
    no_load(monkeypatch)
    assert exits(ax.sf.main) == msg
    assert not conf_dir(ax.root).exists()


def test_fresh_unsupported_config_refuses_before_the_lock(ax, monkeypatch):
    ready(ax.root, {"t_x": candidate.merge(CFG, {"extras.ticker_id": True})})
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "t_x uses ticker identity"
    assert not conf_dir(ax.root).exists()


@pytest.mark.parametrize("victim,col,val,counts", [("data/prices/fresh/raw.parquet", "close", 0.0, "bad cells 0 (50 tickers) 1 (fresh)"), ("data/prices/raw.parquet", "adj_close", np.nan, "bad cells 1 (50 tickers) 0 (fresh)"), ("data/prices/fresh/raw.parquet", "adj_close", -3.0, "bad cells 0 (50 tickers) 1 (fresh)"), ("data/prices/raw.parquet", "close", np.inf, "bad cells 1 (50 tickers) 0 (fresh)")])
def test_fresh_bad_price_cells_refuse_before_the_lock(ax, monkeypatch, capsys, victim, col, val, counts):
    df = tiny_prices()
    df.loc[1, col] = val
    put(ax.root / victim, df)
    for v in ("data/prices/raw.parquet", "data/prices/fresh/raw.parquet"):
        if v != victim:
            put(ax.root / v, tiny_prices())
    ready(ax.root)
    no_load(monkeypatch)
    capsys.readouterr()
    assert exits(ax.sf.main) == "pre-flight failed"
    assert counts in capsys.readouterr().out
    assert not conf_dir(ax.root).exists() and "VOLRISK_FRESH_CONFIRMATION" not in os.environ


def test_fresh_gpu_lock_held_refuses_before_the_lock(ax, monkeypatch):
    ready(ax.root, device="cuda")
    gpulock.LOCK.write_text("Someone\n")
    no_load(monkeypatch)
    assert exits(ax.sf.main) == "gpu lock held"
    assert not conf_dir(ax.root).exists()


def test_fresh_lock_is_written_before_the_fresh_loader_opens(ax, monkeypatch):
    ready(ax.root)
    conf = conf_dir(ax.root)
    seen = []

    def spy(*a, **k):
        seen.append(((conf / "lock").is_file(), os.environ["VOLRISK_FRESH_CONFIRMATION"], os.environ["VOLRISK_CONFIRMATION"], [p.name for p in conf.iterdir()]))
        raise Stop

    monkeypatch.setattr(harness, "load_fresh", spy)
    monkeypatch.setattr(harness, "load_holdout", lambda *a, **k: pytest.fail("holdout opened"))
    with pytest.raises(Stop):
        ax.sf.main()
    assert seen == [(True, "1", "0", ["lock"])]
    assert not (conf / "results.json").exists()
    assert exits(ax.sf.main) == "fresh confirmation already read"


def test_fresh_nonfinite_base_removes_the_lock_and_fits_nothing(ax, monkeypatch, capsys):
    ready(ax.root)
    real = harness.bases
    calls = []

    def bad(*a):
        tr, va = real(*a)
        calls.append(1)
        if len(calls) == 2:
            va = va.copy()
            va.iloc[0, 0] = np.nan
        return tr, va

    def no_fit(*a, **k):
        raise AssertionError("fitted after a failed pre-flight")

    monkeypatch.setattr(harness, "bases", bad)
    monkeypatch.setattr(candidate, "fit_predict", no_fit)
    capsys.readouterr()
    assert exits(ax.sf.main) == "pre-flight failed"
    assert "targets 0 bases 1" in capsys.readouterr().out
    names = [p.name for p in conf_dir(ax.root).iterdir()]
    assert len(names) == 1 and re.fullmatch(r"preflight_failed_\d{8}T\d{6}Z\.txt", names[0])
    txt = (conf_dir(ax.root) / names[0]).read_text()
    assert "targets 0" in txt and "bases 1" in txt


def test_late_filers_lists_missing_and_late_first_filings(ax):
    got = ax.sf.late_filers(ax.root / "data" / "events" / "fresh_events.parquet", pd.Index(FRESH))
    assert got == ["GGG", "KKK"]


def test_fresh_end_to_end(ax, stub, fits, reads, monkeypatch, capsys):
    root = ax.root
    ready(root, {"t_tsfm": TSFM, "t_lgb": CFG})
    conf = conf_dir(root)
    real = harness.load_fresh
    seen = []

    def spy(path, log=None):
        seen.append(((conf / "lock").is_file(), os.environ["VOLRISK_FRESH_CONFIRMATION"], os.environ["VOLRISK_CONFIRMATION"]))
        return real(path, log)

    monkeypatch.setattr(harness, "load_fresh", spy)
    monkeypatch.setattr(harness, "load_holdout", lambda *a, **k: pytest.fail("holdout opened"))
    capsys.readouterr()
    ax.sf.main()
    printed = capsys.readouterr().out
    res = json.loads((conf / "results.json").read_text())
    trials = ["t_tsfm", "t_lgb"]

    assert seen == [(True, "1", "0")]
    log = (root / "DONOTCOMMIT" / "fresh_reads.log").read_text().splitlines()
    assert len(log) == 1 and Path(log[0].split("\t")[-1]).as_posix().endswith("data/prices/fresh/raw.parquet")
    before = [(p, c) for p, c, locked in reads if not locked and ("fresh" in p or "holdout" in p)]
    assert before == [("data/prices/fresh/raw.parquet", ["close", "adj_close"])]
    assert not any("holdout" in p for p, _, _ in reads)
    assert (conf / "lock").is_file()
    assert res["head"] == HEAD and res["primary"] == "t_tsfm" and res["secondaries"] == ["t_lgb"] and res["device"] == "cpu" and res["comparators"] == COMP
    assert res["late_filers"] == ["GGG", "KKK"]
    assert res["tickers"] == {"F1": 3, "F2": 3}
    assert set(res["axes"]) == {"F1", "F2"} and list(res["amendment1"]) == ["F2"]
    assert res["frozen_files"] == json.loads(hashes(root).read_text())["files"]
    assert set(res["config_hashes"]) == set(COMP + trials)
    want = {"dev/chronos2_lpk1_c512", "fresh/chronos2_lpk1_c512", "market/chronos2_mkt_c512", "market/chronos2_vix_c512"}
    assert set(res["cache_sha256"]) == want and len(stub.calls) == 4
    for k, v in res["cache_sha256"].items():
        assert v == hashlib.sha256((conf / "tsfm" / (k.replace("/", "_") + ".parquet")).read_bytes()).hexdigest()
    for a, folds in {"F1": ["2022", "2023", "pooled"], "F2": ["2017", "2018", "2019", "2020", "2021", "pooled"]}.items():
        assert set(res["axes"][a]) == labels(trials)
        assert all([r["fold"] for r in rows] == folds for rows in res["axes"][a].values())
        df = pd.read_parquet(conf / f"forecasts_{a}.parquet")
        assert list(df.columns) == ["rv_fwd", "cand_u009", "cand_u030", "cand_t_tsfm", "cand_t_lgb"] + BASEC
        assert set(df.index.get_level_values("ticker")) == set(FRESH) and np.isfinite(df.to_numpy()).all()
    assert len(fits) == 24
    for f in fits:
        assert set(f["tr"].get_level_values("ticker")) == set(DEV) and set(f["va"].get_level_values("ticker")) == set(FRESH)
        assert set(f["k"]["base_tr"].index.get_level_values("ticker")) == set(DEV) and set(f["k"]["base_va"].index.get_level_values("ticker")) == set(FRESH)
    md = (conf / "tables.md").read_text()
    assert printed.strip().endswith(md.split("\n\n", 1)[1].strip())
    n_tables = 2 * len(labels(trials)) + 1
    assert md.count(FRESH_FOOTER) == n_tables and md.count("GGG, KKK.") == n_tables and md.count("survived to 2026") == n_tables
    assert "development read" not in md
    assert exits(ax.sf.main) == "fresh confirmation already read"
    assert len((root / "DONOTCOMMIT" / "fresh_reads.log").read_text().splitlines()) == 1


def test_fresh_script_refuses_arguments(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPTS / "score_fresh.py"), "extra"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode != 0 and "no arguments accepted" in p.stderr


@pytest.fixture
def fr(ax):
    fz = load("freeze_fresh", "freeze_fresh.py")
    fz.root = ax.root
    return SimpleNamespace(fz=fz, root=ax.root, state=ax.state)


def lay_fresh(fr, trials):
    root = fr.root
    setup_diag(root, {})
    for n, c in trials.items():
        put_cfg(root / "runs" / "volrisk" / "trials" / n / "config.json", c)
    for f in fr.fz.OTHER + fr.fz.DATA + fr.fz.FRESH:
        if not (root / f).exists():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(f"dummy {f}\n")


def fdir(root):
    return root / "runs" / "volrisk" / "fresh_frozen"


def freeze_toy(fr, trials=None, device="cpu"):
    trials = trials or {"t_lgb": CFG, "t_tsfm": TSFM}
    lay_fresh(fr, trials)
    n = list(trials)
    fr.fz.main(n[0], n[1:], device)
    authorize(fr.root)
    return n


def test_freeze_fresh_writes_every_key_and_hash(fr, capsys):
    root = fr.root
    lay_fresh(fr, {"t_lgb": CFG, "t_tsfm": TSFM})
    fr.fz.main("t_lgb", ["t_tsfm"], "cuda")
    meta = json.loads(hashes(root).read_text())
    assert list(meta) == ["horizon", "head", "trials", "device", "utc", "backbones", "files"]
    assert meta["horizon"] == 5 and meta["head"] == HEAD and meta["trials"] == ["t_lgb", "t_tsfm"] and meta["device"] == "cuda"
    assert meta["utc"].endswith("+00:00")
    chronos = {"repo": tsfm.REPO, "revision": tsfm.REVISION, "package": version("chronos-forecasting")}
    exaone = {"repo": tsfm.EXAONE_REPO, "revision": tsfm.EXAONE_REVISION, "package": version("exaone-forecast")}
    assert meta["backbones"] == {"chronos2": chronos, "exaone": exaone}
    want = ["runs/volrisk/fresh_frozen/config_t_lgb.json", "runs/volrisk/fresh_frozen/config_t_tsfm.json", "runs/volrisk/frozen/config_u009.json", "runs/volrisk/frozen/config_u030.json"] + VFILES
    want += ["pipeline/data.py", "scripts/run_vol.py", "scripts/cache_tsfm.py", "scripts/report_calm.py", "scripts/score_fresh.py", "scripts/freeze_fresh.py"]
    want += ["data/prices/raw.parquet", "data/prices/closes.parquet", "data/prices/manifest.json", "data/prices/external/vix.parquet", "data/prices/external/gspc.parquet", "data/prices/external/manifest.json"]
    want += ["data/events/events.parquet", "data/events/manifest.json", "configs/fresh_universe.txt"]
    want += ["data/prices/fresh/raw.parquet", "data/prices/fresh/closes.parquet", "data/prices/fresh/manifest.json", "data/events/fresh_events.parquet", "data/events/fresh_manifest.json"]
    assert list(meta["files"]) == want
    assert not any("holdout" in f for f in meta["files"])
    for f, h in meta["files"].items():
        assert h == hashlib.sha256((root / f).read_bytes()).hexdigest()
    for n in ("t_lgb", "t_tsfm"):
        assert (fdir(root) / f"config_{n}.json").read_bytes() == (root / "runs" / "volrisk" / "trials" / n / "config.json").read_bytes()
    out = capsys.readouterr().out.splitlines()
    assert out == ["froze t_lgb, t_tsfm", f"head={HEAD}", f"hashes_sha256={hashlib.sha256(hashes(root).read_bytes()).hexdigest()}"]


def test_freeze_fresh_without_secondaries(fr):
    lay_fresh(fr, {"t_lgb": CFG})
    fr.fz.main("t_lgb", [], "cpu")
    meta = json.loads(hashes(fr.root).read_text())
    assert meta["trials"] == ["t_lgb"] and meta["device"] == "cpu"


def test_freeze_fresh_refuses_existing_folder(fr):
    lay_fresh(fr, {"t_lgb": CFG})
    fdir(fr.root).mkdir(parents=True)
    assert exits(fr.fz.main, "t_lgb", [], "cpu") == "fresh_frozen already exists"
    assert list(fdir(fr.root).iterdir()) == []


def test_freeze_fresh_refuses_duplicate_names(fr):
    lay_fresh(fr, {"t_lgb": CFG})
    assert exits(fr.fz.main, "t_lgb", ["t_lgb"], "cpu") == "duplicate trial names"
    assert not fdir(fr.root).exists()


@pytest.mark.parametrize("trial,secs", [("u009", []), ("u030", []), ("t_lgb", ["u030"])])
def test_freeze_fresh_refuses_comparator_names(fr, trial, secs):
    lay_fresh(fr, {"t_lgb": CFG})
    assert exits(fr.fz.main, trial, secs, "cpu") == "comparator names cannot be trials"
    assert not fdir(fr.root).exists()


def test_freeze_fresh_refuses_dirty_tree(fr):
    lay_fresh(fr, {"t_lgb": CFG})
    fr.state["dirty"] = " M volrisk/candidate.py"
    assert exits(fr.fz.main, "t_lgb", [], "cpu") == "dirty tree"
    assert not fdir(fr.root).exists()


@pytest.mark.parametrize("victim", ["runs/volrisk/trials/t_tsfm/config.json", "runs/volrisk/frozen/config_u030.json", "scripts/score_fresh.py", "data/prices/fresh/manifest.json", "data/events/fresh_manifest.json", "configs/fresh_universe.txt"])
def test_freeze_fresh_refuses_a_missing_input(fr, victim):
    lay_fresh(fr, {"t_lgb": CFG, "t_tsfm": TSFM})
    (fr.root / victim).unlink()
    msg = exits(fr.fz.main, "t_lgb", ["t_tsfm"], "cpu")
    assert msg.startswith("missing inputs") and victim in msg
    assert not fdir(fr.root).exists()


@pytest.mark.parametrize("where", ["primary", "secondary"])
@pytest.mark.parametrize("over", [{"model": "gru"}, {"model": "har_vix"}, {"model": "resid_lgb"}, {"extras.ticker_id": True}])
def test_freeze_fresh_refuses_unsupported_configs(fr, where, over):
    bad = candidate.merge(CFG, over)
    cfgs = {"t_x": bad, "t_lgb": CFG} if where == "primary" else {"t_lgb": CFG, "t_x": bad}
    lay_fresh(fr, cfgs)
    n = list(cfgs)
    assert exits(fr.fz.main, n[0], n[1:], "cpu") == "t_x uses ticker identity or an unsupported model"
    assert not fdir(fr.root).exists()


def test_fresh_scorer_accepts_a_toy_freeze_up_to_the_preflight(fr, ax, monkeypatch, capsys):
    freeze_toy(fr, device="cuda")
    gpulock.LOCK.write_text("Someone\n")
    no_load(monkeypatch)
    capsys.readouterr()
    assert exits(ax.sf.main) == "gpu lock held"
    assert "pre-flight prices: bad cells 0 (50 tickers) 0 (fresh)" in capsys.readouterr().out
    assert not conf_dir(fr.root).exists()


@pytest.mark.parametrize("case,msg", [("lock", "fresh confirmation already read"), ("results", "fresh confirmation already read"), ("file", "hash mismatch: data/prices/fresh/closes.parquet"), ("head", "head mismatch"), ("dirty", "dirty tree"), ("noauth", "not authorized"), ("pin", "authorization does not pin the freeze")])
def test_fresh_scorer_refuses_a_toy_freeze_that_was_altered(fr, ax, monkeypatch, case, msg):
    root = fr.root
    freeze_toy(fr)
    conf = conf_dir(root)
    if case in ("lock", "results"):
        conf.mkdir(parents=True)
        (conf / ("lock" if case == "lock" else "results.json")).write_text("x\n")
    if case == "file":
        (root / "data" / "prices" / "fresh" / "closes.parquet").write_text("edited\n")
    if case == "head":
        meta = json.loads(hashes(root).read_text())
        hashes(root).write_text(json.dumps(meta | {"head": "b" * 40}, indent=2) + "\n")
    if case == "dirty":
        fr.state["dirty"] = " M volrisk/candidate.py"
    if case == "noauth":
        (root / "DONOTCOMMIT" / "fresh_authorized.txt").unlink()
    if case == "pin":
        authorize(root, f"The Lead authorizes the single fresh read.\nhead={HEAD}\nhashes_sha256={'0' * 64}\n")
    before = sorted(p.name for p in conf.iterdir()) if conf.exists() else None
    no_load(monkeypatch)
    assert exits(ax.sf.main) == msg
    assert (sorted(p.name for p in conf.iterdir()) if conf.exists() else None) == before
    assert not (root / "DONOTCOMMIT" / "fresh_reads.log").exists() and "VOLRISK_FRESH_CONFIRMATION" not in os.environ
