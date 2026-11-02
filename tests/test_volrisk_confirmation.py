import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pipeline.data import sessions
from test_volrisk import sim_close, toy_long
from volrisk import candidate, harness

DEV = ["AAA", "BBB", "CCC"]
HOLD = ["HHH", "III"]
CFG = candidate.merge(candidate.CONFIG, {"params.min_data_in_leaf": 20, "params.num_threads": 2, "rounds": 30, "early_stop": 5})
GAMMA = candidate.merge(CFG, {"loss": "gamma"})
BASED = candidate.merge(GAMMA, {"base": "har_pooled"})
LBASE = candidate.merge(BASED, {"base_feature": True})
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HEAD = "a" * 40
VFILES = ["volrisk/__init__.py", "volrisk/candidate.py", "volrisk/harness.py"]
OTHER = ["pipeline/data.py", "scripts/run_vol.py", "scripts/freeze_candidate.py", "scripts/score_confirmation.py"]
DATA = ["data/prices/raw.parquet", "data/prices/holdout/raw.parquet", "data/prices/external/vix.parquet", "data/prices/external/gspc.parquet", "data/events/events.parquet", "data/events/holdout_events.parquet"]
PRICES = DATA[:2]
TRIO = {"u030": BASED, "u009": GAMMA, "q028": LBASE}


class Stop(Exception):
    pass


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def put(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def events(tickers):
    rows = []
    for i, t in enumerate(tickers):
        for d in pd.date_range("2014-02-10", "2023-12-01", freq="91D") + pd.Timedelta(days=3 * i):
            rows.append({"ticker": t, "accepted_et": f"{d.date()} 16:30:00", "items": "2.02,9.01"})
    return pd.DataFrame(rows)


def ext_frames(idx):
    spx = sim_close(idx, ["SPX"], seed=9)["SPX"]
    rng = np.random.default_rng(2)
    date = idx.astype("datetime64[ms]")
    vc = 15 + 5 * np.sin(np.arange(len(idx)) / 40) + rng.uniform(0, 1, len(idx))
    vix = pd.DataFrame({"date": date, "open": vc, "high": vc + 1, "low": vc - 1, "close": vc})
    gspc = pd.DataFrame({"date": date, "open": spx.to_numpy(), "high": spx.to_numpy() * 1.004, "low": spx.to_numpy() * 0.996, "close": spx.to_numpy(), "volume": 1e9})
    return vix, gspc


def tiny_prices():
    return pd.DataFrame({"close": [1.0, 2.0], "adj_close": [1.0, 2.0]})


def expected(names, suf=""):
    return VFILES + OTHER + [f"runs/volrisk/frozen{suf}/config_{n}.json" for n in names] + DATA


def lay(root, cfgs, suf=""):
    for f in VFILES + OTHER + DATA:
        p = root / f
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        if f in PRICES:
            put(p, tiny_prices())
        else:
            p.write_text(f"dummy {f}\n")
    for n, cfg in cfgs.items():
        p = root / "runs" / "volrisk" / f"trials{suf}" / n / "config.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(cfg, indent=2) + "\n")


def hashes_path(root, suf=""):
    return root / "runs" / "volrisk" / f"frozen{suf}" / "hashes.json"


def authorize(root, text=None, suf=""):
    hp = hashes_path(root, suf)
    head = json.loads(hp.read_text())["head"]
    pins = f"head={head}\nhashes_sha256={hashlib.sha256(hp.read_bytes()).hexdigest()}\n"
    p = root / "DONOTCOMMIT" / f"confirmation_authorized{suf}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("The Lead authorizes the single confirmation read.\n" + pins if text is None else text)


def ready(env, cfgs=None):
    fz, sc, root, state = env
    cfgs = cfgs or {"u030": CFG}
    lay(root, cfgs)
    names = list(cfgs)
    fz.main(names[0], names[1:])
    authorize(root)


def no_compute(monkeypatch, sc):
    def boom(*a, **k):
        raise AssertionError("computed before the guards passed")

    monkeypatch.setattr(sc.harness, "load_wide", boom)


def refused(sc, msg=None):
    with pytest.raises(SystemExit) as e:
        sc.main()
    assert msg is None or e.value.code == msg
    return e.value.code


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    d = tmp_path_factory.mktemp("src")
    idx = sessions("2014-01-02", "2023-12-31")
    idx_h = sessions("2014-01-02", "2024-01-12")
    put(d / "data" / "prices" / "raw.parquet", toy_long(sim_close(idx, DEV, seed=5)))
    put(d / "data" / "prices" / "holdout" / "raw.parquet", toy_long(sim_close(idx_h, HOLD, seed=6)))
    vix, gspc = ext_frames(idx_h)
    put(d / "data" / "prices" / "external" / "vix.parquet", vix)
    put(d / "data" / "prices" / "external" / "gspc.parquet", gspc)
    put(d / "data" / "events" / "events.parquet", events(DEV))
    put(d / "data" / "events" / "holdout_events.parquet", events(HOLD))
    return d


@pytest.fixture
def env(tmp_path, monkeypatch):
    fz = load("freeze_candidate", "freeze_candidate.py")
    sc = load("score_confirmation", "score_confirmation.py")
    state = {"head": HEAD, "dirty": ""}

    def fake(*a):
        if a == ("rev-parse", "HEAD"):
            return state["head"]
        if a == ("status", "--porcelain"):
            return state["dirty"]
        if a == ("ls-files", "volrisk"):
            return "\n".join(VFILES)
        raise AssertionError(a)

    for m in (fz, sc):
        monkeypatch.setattr(m, "root", tmp_path)
        monkeypatch.setattr(m, "git", fake)
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "0")
    return fz, sc, tmp_path, state


@pytest.fixture
def toy(env, src, monkeypatch):
    fz, sc, root, state = env
    shutil.copytree(src / "data", root / "data")
    (root / "scripts").mkdir()
    shutil.copy(SCRIPTS / "run_vol.py", root / "scripts" / "run_vol.py")
    real_train = harness.lgb.train
    monkeypatch.setattr(harness.lgb, "train", lambda params, *a, **k: real_train(params | {"num_threads": 2}, *a, **k))
    return env


def test_freeze_writes_hashes_and_all_configs(env):
    fz, sc, root, state = env
    lay(root, TRIO)
    fz.main("u030", ["u009", "q028"])
    out = root / "runs" / "volrisk" / "frozen"
    for n in TRIO:
        assert (out / f"config_{n}.json").read_bytes() == (root / "runs" / "volrisk" / "trials" / n / "config.json").read_bytes()
    meta = json.loads(hashes_path(root).read_text())
    assert meta["trial"] == "u030" and meta["secondaries"] == ["u009", "q028"]
    assert meta["head"] == HEAD and meta["utc"].endswith("+00:00") and meta["horizon"] == 5
    assert list(meta["files"]) == expected(TRIO)
    for f, h in meta["files"].items():
        assert h == hashlib.sha256((root / f).read_bytes()).hexdigest()


def test_freeze_without_secondaries(env):
    fz, sc, root, state = env
    lay(root, {"u030": CFG})
    fz.main("u030", [])
    meta = json.loads(hashes_path(root).read_text())
    assert meta["secondaries"] == [] and list(meta["files"]) == expected(["u030"])


def test_freeze_refuses_dirty_tree(env):
    fz, sc, root, state = env
    lay(root, TRIO)
    state["dirty"] = " M volrisk/candidate.py"
    with pytest.raises(SystemExit) as e:
        fz.main("u030", ["u009", "q028"])
    assert e.value.code == "dirty tree"
    assert not (root / "runs" / "volrisk" / "frozen").exists()


def test_freeze_refuses_existing_dir(env):
    fz, sc, root, state = env
    lay(root, TRIO)
    (root / "runs" / "volrisk" / "frozen").mkdir(parents=True)
    with pytest.raises(SystemExit):
        fz.main("u030", ["u009", "q028"])
    assert list((root / "runs" / "volrisk" / "frozen").iterdir()) == []


@pytest.mark.parametrize("where", ["primary", "secondary"])
@pytest.mark.parametrize("over", [{"extras.ticker_id": True}, {"model": "har_vix"}, {"model": "resid_lgb"}])
def test_freeze_refuses_ticker_identity(env, where, over):
    fz, sc, root, state = env
    bad = candidate.merge(CFG, over)
    cfgs = {"u030": bad, "u009": CFG} if where == "primary" else {"u030": CFG, "u009": bad}
    lay(root, cfgs)
    with pytest.raises(SystemExit) as e:
        fz.main("u030", ["u009"])
    assert "ticker identity" in e.value.code
    assert not (root / "runs" / "volrisk" / "frozen").exists()


@pytest.mark.parametrize("victim", ["data/events/holdout_events.parquet", "runs/volrisk/trials/u009/config.json", "pipeline/data.py"])
def test_freeze_refuses_missing_input_without_leaving_dir(env, victim):
    fz, sc, root, state = env
    lay(root, {"u030": CFG, "u009": CFG})
    (root / victim).unlink()
    with pytest.raises(SystemExit) as e:
        fz.main("u030", ["u009"])
    assert e.value.code.startswith("missing inputs") and victim in e.value.code
    assert not (root / "runs" / "volrisk" / "frozen").exists()


def test_freeze_refuses_duplicate_names(env):
    fz, sc, root, state = env
    lay(root, {"u030": CFG})
    with pytest.raises(SystemExit):
        fz.main("u030", ["u030"])
    assert not (root / "runs" / "volrisk" / "frozen").exists()


def test_not_authorized_writes_nothing(env, monkeypatch):
    fz, sc, root, state = env
    lay(root, {"u030": CFG})
    fz.main("u030", [])
    no_compute(monkeypatch, sc)
    refused(sc, "not authorized")
    assert not (root / "runs" / "volrisk" / "confirmation").exists()
    assert not harness.confirmation_enabled()


def test_short_authorization_text(env, monkeypatch):
    ready(env)
    fz, sc, root, state = env
    authorize(root, "yes\n")
    no_compute(monkeypatch, sc)
    refused(sc, "authorization text too short")
    assert not (root / "runs" / "volrisk" / "confirmation").exists()


def test_head_mismatch(env, monkeypatch):
    ready(env)
    fz, sc, root, state = env
    state["head"] = "b" * 40
    no_compute(monkeypatch, sc)
    refused(sc, "head mismatch")
    assert not (root / "runs" / "volrisk" / "confirmation").exists()


def test_dirty_tree(env, monkeypatch):
    ready(env)
    fz, sc, root, state = env
    state["dirty"] = "?? scripts/new.py"
    no_compute(monkeypatch, sc)
    refused(sc, "dirty tree")
    assert not (root / "runs" / "volrisk" / "confirmation").exists()


@pytest.mark.parametrize("keep", ["head", "hashes"])
def test_authorization_must_pin_head_and_hashes(env, monkeypatch, keep):
    ready(env)
    fz, sc, root, state = env
    head = f"head={HEAD}\n"
    pin = f"hashes_sha256={hashlib.sha256(hashes_path(root).read_bytes()).hexdigest()}\n"
    authorize(root, "The Lead authorizes the single read.\n" + (head if keep == "head" else pin))
    no_compute(monkeypatch, sc)
    refused(sc, "authorization does not pin the freeze")
    assert not (root / "runs" / "volrisk" / "confirmation").exists()


@pytest.mark.parametrize("edit", ["head", "files", "secondaries"])
def test_edited_hashes_json_is_detected_by_the_pin(env, monkeypatch, edit):
    ready(env, {"u030": CFG, "u009": CFG})
    fz, sc, root, state = env
    meta = json.loads(hashes_path(root).read_text())
    if edit == "head":
        state["head"] = "b" * 40
        meta["head"] = "b" * 40
    elif edit == "files":
        meta["files"] = {}
    else:
        meta["secondaries"] = []
    hashes_path(root).write_text(json.dumps(meta, indent=2) + "\n")
    no_compute(monkeypatch, sc)
    refused(sc, "authorization does not pin the freeze")
    assert not (root / "runs" / "volrisk" / "confirmation").exists()


@pytest.mark.parametrize("name", ["lock", "results.json"])
def test_already_read_writes_nothing(env, monkeypatch, name):
    ready(env)
    fz, sc, root, state = env
    conf = root / "runs" / "volrisk" / "confirmation"
    conf.mkdir(parents=True)
    (conf / name).write_text("x")
    no_compute(monkeypatch, sc)
    refused(sc, "confirmation already read")
    assert [p.name for p in conf.iterdir()] == [name]
    assert (conf / name).read_text() == "x"
    assert not harness.confirmation_enabled()


@pytest.mark.parametrize("victim", ["data/prices/raw.parquet", "volrisk/candidate.py", "pipeline/data.py", "scripts/score_confirmation.py", "scripts/run_vol.py", "runs/volrisk/frozen/config_u009.json"])
def test_hash_mismatch_refuses(env, monkeypatch, victim):
    ready(env, {"u030": CFG, "u009": CFG})
    fz, sc, root, state = env
    p = root / victim
    p.write_bytes(p.read_bytes() + b"x")
    no_compute(monkeypatch, sc)
    code = refused(sc)
    assert code.startswith("hash mismatch") and victim in code
    assert not (root / "runs" / "volrisk" / "confirmation").exists()
    assert not harness.confirmation_enabled()


def test_hash_mismatch_lists_missing_file_and_every_change(env, monkeypatch):
    ready(env)
    fz, sc, root, state = env
    (root / "data" / "events" / "holdout_events.parquet").unlink()
    (root / "volrisk" / "harness.py").write_text("changed")
    no_compute(monkeypatch, sc)
    code = refused(sc)
    assert "data/events/holdout_events.parquet" in code and "volrisk/harness.py" in code
    assert "volrisk/candidate.py" not in code


@pytest.mark.parametrize("victim,col,val,counts", [
    ("data/prices/holdout/raw.parquet", "close", 0.0, "bad cells 0 (50 tickers) 1 (holdout)"),
    ("data/prices/raw.parquet", "adj_close", np.nan, "bad cells 1 (50 tickers) 0 (holdout)"),
    ("data/prices/holdout/raw.parquet", "adj_close", -3.0, "bad cells 0 (50 tickers) 1 (holdout)"),
    ("data/prices/raw.parquet", "close", np.inf, "bad cells 1 (50 tickers) 0 (holdout)")
])
def test_nonpositive_or_nonfinite_close_refuses_before_the_lock(env, monkeypatch, capsys, victim, col, val, counts):
    fz, sc, root, state = env
    lay(root, {"u030": CFG})
    df = tiny_prices()
    df.loc[1, col] = val
    put(root / victim, df)
    fz.main("u030", [])
    authorize(root)
    no_compute(monkeypatch, sc)
    capsys.readouterr()
    refused(sc, "pre-flight failed")
    assert counts in capsys.readouterr().out
    assert not (root / "runs" / "volrisk" / "confirmation").exists()
    assert not harness.confirmation_enabled()


def test_lock_is_written_before_any_computation(env, monkeypatch):
    ready(env)
    fz, sc, root, state = env
    conf = root / "runs" / "volrisk" / "confirmation"
    seen = []

    def spy(*a, **k):
        seen.append(((conf / "lock").is_file(), harness.confirmation_enabled(), [p.name for p in conf.iterdir()]))
        raise Stop

    monkeypatch.setattr(sc.harness, "load_wide", spy)
    with pytest.raises(Stop):
        sc.main()
    assert seen == [(True, True, ["lock"])]
    assert not (conf / "results.json").exists()
    refused(sc, "confirmation already read")


def set_h(monkeypatch, h):
    monkeypatch.setattr(harness, "H", h)
    monkeypatch.setattr(harness, "HSUF", "" if h == 5 else f"_h{h}")


def test_horizon_22_paths_carry_the_suffix(env, monkeypatch):
    fz, sc, root, state = env
    set_h(monkeypatch, 22)
    cfgs = {"u030": CFG, "u009": CFG}
    lay(root, cfgs, "_h22")
    fz.main("u030", ["u009"])
    runs = root / "runs" / "volrisk"
    assert (runs / "frozen_h22").is_dir() and not (runs / "frozen").exists()
    meta = json.loads(hashes_path(root, "_h22").read_text())
    assert meta["horizon"] == 22 and list(meta["files"]) == expected(list(cfgs), "_h22")
    authorize(root, suf="_h22")
    seen = []

    def spy(*a, **k):
        seen.append(sorted(p.name for p in runs.iterdir() if p.name.startswith("confirmation")))
        raise Stop

    monkeypatch.setattr(sc.harness, "load_wide", spy)
    with pytest.raises(Stop):
        sc.main()
    assert seen == [["confirmation_h22"]] and (runs / "confirmation_h22" / "lock").is_file()
    refused(sc, "confirmation already read")


def test_horizon_22_ignores_the_default_authorization(env, monkeypatch):
    fz, sc, root, state = env
    set_h(monkeypatch, 22)
    lay(root, {"u030": CFG}, "_h22")
    fz.main("u030", [])
    authorize(root, suf="_h22")
    (root / "DONOTCOMMIT" / "confirmation_authorized_h22.txt").rename(root / "DONOTCOMMIT" / "confirmation_authorized.txt")
    no_compute(monkeypatch, sc)
    refused(sc, "not authorized")
    assert not (root / "runs" / "volrisk" / "confirmation_h22").exists()


@pytest.mark.parametrize("frozen_h,edited", [(5, 22), (22, 5)])
def test_horizon_mismatch_refuses(env, monkeypatch, frozen_h, edited):
    fz, sc, root, state = env
    set_h(monkeypatch, frozen_h)
    suf = "" if frozen_h == 5 else "_h22"
    lay(root, {"u030": CFG}, suf)
    fz.main("u030", [])
    meta = json.loads(hashes_path(root, suf).read_text())
    meta["horizon"] = edited
    hashes_path(root, suf).write_text(json.dumps(meta, indent=2) + "\n")
    authorize(root, suf=suf)
    no_compute(monkeypatch, sc)
    refused(sc, "horizon mismatch")
    assert not (root / "runs" / "volrisk" / f"confirmation{suf}").exists()


def test_script_refuses_arguments(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPTS / "score_confirmation.py"), "extra"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode != 0 and "no arguments accepted" in p.stderr


def test_nonfinite_base_removes_the_lock_and_fits_nothing(toy, monkeypatch, capsys):
    fz, sc, root, state = toy
    ready(toy, {"u030": BASED})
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
    refused(sc, "pre-flight failed")
    out = capsys.readouterr().out
    assert "targets 0 bases 1" in out
    conf = root / "runs" / "volrisk" / "confirmation"
    names = [p.name for p in conf.iterdir()]
    assert len(names) == 1 and re.fullmatch(r"preflight_failed_\d{8}T\d{6}Z\.txt", names[0])
    txt = (conf / names[0]).read_text()
    assert "targets 0" in txt and "bases 1" in txt
    assert not (conf / "lock").exists() and not (conf / "results.json").exists()


def test_end_to_end_three_configs_on_toy_universes(toy, monkeypatch, capsys):
    fz, sc, root, state = toy
    ready(toy, TRIO)
    calls = []
    fits = []
    orig = candidate.features
    orig_fit = candidate.fit_predict

    def stub(wide, ext, panel, events_path="data/events/events.parquet", market_wide=None):
        calls.append({"tickers": list(wide["aclose"].columns), "events": Path(events_path).name, "market": None if market_wide is None else list(market_wide["aclose"].columns)})
        out = orig(wide, ext, panel, events_path, market_wide=market_wide)
        out.iloc[0, 0] = np.nan
        return out

    def spy(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=None, base_tr=None):
        fits.append({"key": (cfg["loss"], cfg["base"], cfg["base_feature"]), "n_tr": len(X_tr), "n_va": len(X_va), "base_tr": base_tr, "base_va": base_va})
        return orig_fit(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=base_va, base_tr=base_tr)

    monkeypatch.setattr(candidate, "features", stub)
    monkeypatch.setattr(candidate, "fit_predict", spy)
    capsys.readouterr()
    sc.main()
    out = capsys.readouterr().out
    conf = root / "runs" / "volrisk" / "confirmation"

    assert calls == [{"tickers": DEV, "events": "events.parquet", "market": None}, {"tickers": HOLD, "events": "holdout_events.parquet", "market": DEV}]
    assert (conf / "lock").is_file() and harness.confirmation_enabled()
    assert len(fits) == 21
    assert Counter(f["key"] for f in fits) == {("gamma", "har_pooled", False): 7, ("gamma", None, False): 7, ("gamma", "har_pooled", True): 7}
    for fit in fits:
        assert len(fit["base_tr"]) == fit["n_tr"] and len(fit["base_va"]) == fit["n_va"]
        assert list(fit["base_tr"].columns) == ["garch", "ewma", "har_pooled"] == list(fit["base_va"].columns)
        assert set(fit["base_tr"].index.get_level_values("ticker")) == set(DEV)
        assert np.isfinite(fit["base_tr"].to_numpy()).all() and np.isfinite(fit["base_va"].to_numpy()).all()
    assert fits[0]["base_tr"] is fits[3]["base_tr"]
    for fit in fits[:3]:
        assert set(fit["base_va"].index.get_level_values("ticker")) == set(DEV)
    for fit in fits[3:]:
        assert set(fit["base_va"].index.get_level_values("ticker")) == set(HOLD)

    res = json.loads((conf / "results.json").read_text())
    assert res["horizon"] == 5
    assert res["primary"] == "u030" and res["secondaries"] == ["u009", "q028"] and res["head"] == HEAD
    assert set(res["config_hashes"]) == set(TRIO)
    assert res["tickers"] == {"dev50": 3, "holdout": 2, "holdout_folds": 2}
    labels = {f"{n} vs {r}" for n in TRIO for r in ("garch", "har_pooled")} | {"har_pooled"} | {f"{c} vs har_pooled" for c in harness.COLS if c != "har_pooled"}
    for ax, folds in [("dev50", ["2022", "pooled"]), ("holdout", ["2022", "pooled"]), ("holdout_folds", ["2017", "2018", "2019", "2020", "2021", "pooled"])]:
        assert set(res["axes"][ax]) == labels
        for rows in res["axes"][ax].values():
            assert [r["fold"] for r in rows] == folds
        for n in TRIO:
            assert np.isfinite(res["axes"][ax][f"{n} vs garch"][-1]["qlike"])

    files = sorted(p.name for p in conf.glob("forecasts_*.parquet"))
    assert files == sorted(["forecasts_dev50_2022.parquet", "forecasts_holdout_2022.parquet"] + [f"forecasts_holdout_folds_{y}.parquet" for y in harness.FOLD_YEARS])
    assert sorted(res["forecasts_sha256"]) == files
    for fn in files:
        df = pd.read_parquet(conf / fn)
        assert list(df.columns) == ["rv_fwd", "cand_u030", "cand_u009", "cand_q028"] + harness.COLS
        assert np.isfinite(df.to_numpy()).all() and (df.to_numpy() > 0).all()
        assert res["forecasts_sha256"][fn] == hashlib.sha256((conf / fn).read_bytes()).hexdigest()

    a = pd.read_parquet(conf / "forecasts_dev50_2022.parquet")
    b = pd.read_parquet(conf / "forecasts_holdout_2022.parquet")
    da, db = a.index.get_level_values("date"), b.index.get_level_values("date")
    assert da.min() == db.min() and da.max() == db.max() and da.max() <= pd.Timestamp("2023-12-31")
    assert set(a.index.get_level_values("ticker")) == set(DEV) and set(b.index.get_level_values("ticker")) == set(HOLD)
    assert da.min() == pd.Timestamp("2022-01-03")
    f17 = pd.read_parquet(conf / "forecasts_holdout_folds_2017.parquet")
    assert set(f17.index.get_level_values("date").year) == {2017}

    md = (conf / "tables.md").read_text()
    assert out.strip().endswith(md.strip())
    assert re.search(r"pre-flight counts: targets 0 bases 0 features50 [1-9]\d* featuresh [1-9]\d*", out)
    assert md.index("### u030 vs garch") < md.index("### u030 vs har_pooled") < md.index("### u009 vs garch") < md.index("### q028 vs garch") < md.index("### rv5 vs har_pooled")
    assert "across 3 tickers" in md and "across 2 tickers" in md and "across 50 tickers" not in md

    refused(sc, "confirmation already read")
