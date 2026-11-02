import hashlib
import importlib.util
import json
import shutil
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
BASED = candidate.merge(CFG, {"loss": "gamma", "base": "har_pooled"})
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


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
    monkeypatch.setattr(fz, "root", tmp_path)
    monkeypatch.setattr(sc, "root", tmp_path)
    monkeypatch.setenv("VOLRISK_CONFIRMATION", "0")
    return fz, sc, tmp_path


def lay(fz, root, cfg=CFG):
    for f in fz.FILES:
        p = root / f
        if f != fz.CFG and not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"dummy {f}\n")
    p = root / "runs" / "volrisk" / "trials" / "t1" / "config.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(cfg, indent=2) + "\n")


def authorize(root):
    p = root / "DONOTCOMMIT" / "confirmation_authorized.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("ok\n")


def no_compute(monkeypatch, sc):
    def boom(*a, **k):
        raise AssertionError("computed before the guards passed")

    monkeypatch.setattr(sc.harness, "load_wide", boom)


def test_freeze_writes_hashes_and_config(env):
    fz, sc, root = env
    lay(fz, root)
    fz.main("t1")
    out = root / "runs" / "volrisk" / "frozen"
    assert (out / "config.json").read_bytes() == (root / "runs" / "volrisk" / "trials" / "t1" / "config.json").read_bytes()
    meta = json.loads((out / "hashes.json").read_text())
    assert list(meta["files"]) == fz.FILES
    assert meta["trial"] == "t1" and meta["head"] and meta["utc"].endswith("+00:00")
    for f, h in meta["files"].items():
        assert h == hashlib.sha256((root / f).read_bytes()).hexdigest()


def test_freeze_refuses_existing_dir(env):
    fz, sc, root = env
    lay(fz, root)
    (root / "runs" / "volrisk" / "frozen").mkdir(parents=True)
    with pytest.raises(SystemExit):
        fz.main("t1")
    assert list((root / "runs" / "volrisk" / "frozen").iterdir()) == []


@pytest.mark.parametrize("over", [{"extras.ticker_id": True}, {"model": "har_vix"}, {"model": "resid_lgb"}])
def test_freeze_refuses_ticker_identity(env, over):
    fz, sc, root = env
    lay(fz, root, candidate.merge(CFG, over))
    with pytest.raises(SystemExit):
        fz.main("t1")
    assert not (root / "runs" / "volrisk" / "frozen").exists()


def test_freeze_refuses_missing_file_without_leaving_dir(env):
    fz, sc, root = env
    lay(fz, root)
    (root / "data" / "events" / "holdout_events.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        fz.main("t1")
    assert not (root / "runs" / "volrisk" / "frozen").exists()


def test_not_authorized_writes_nothing(env, monkeypatch):
    fz, sc, root = env
    lay(fz, root)
    fz.main("t1")
    no_compute(monkeypatch, sc)
    with pytest.raises(SystemExit) as e:
        sc.main()
    assert e.value.code == "not authorized"
    assert not (root / "runs" / "volrisk" / "confirmation").exists()
    assert not harness.confirmation_enabled()


@pytest.mark.parametrize("name", ["lock", "results.json"])
def test_already_read_writes_nothing(env, monkeypatch, name):
    fz, sc, root = env
    lay(fz, root)
    fz.main("t1")
    authorize(root)
    conf = root / "runs" / "volrisk" / "confirmation"
    conf.mkdir(parents=True)
    (conf / name).write_text("x")
    no_compute(monkeypatch, sc)
    with pytest.raises(SystemExit) as e:
        sc.main()
    assert e.value.code == "confirmation already read"
    assert [p.name for p in conf.iterdir()] == [name]
    assert (conf / name).read_text() == "x"
    assert not harness.confirmation_enabled()


@pytest.mark.parametrize("victim", ["data/prices/raw.parquet", "volrisk/candidate.py", "scripts/score_confirmation.py", "runs/volrisk/frozen/config.json"])
def test_hash_mismatch_refuses(env, monkeypatch, victim):
    fz, sc, root = env
    lay(fz, root)
    fz.main("t1")
    authorize(root)
    p = root / victim
    p.write_bytes(p.read_bytes() + b"x")
    no_compute(monkeypatch, sc)
    with pytest.raises(SystemExit) as e:
        sc.main()
    assert e.value.code.startswith("hash mismatch") and victim in e.value.code
    assert not (root / "runs" / "volrisk" / "confirmation").exists()
    assert not harness.confirmation_enabled()


def test_hash_mismatch_lists_missing_file_and_every_change(env, monkeypatch):
    fz, sc, root = env
    lay(fz, root)
    fz.main("t1")
    authorize(root)
    (root / "data" / "events" / "holdout_events.parquet").unlink()
    (root / "volrisk" / "harness.py").write_text("changed")
    no_compute(monkeypatch, sc)
    with pytest.raises(SystemExit) as e:
        sc.main()
    assert "data/events/holdout_events.parquet" in e.value.code and "volrisk/harness.py" in e.value.code
    assert "volrisk/candidate.py" not in e.value.code


def test_lock_is_written_before_any_computation(env, monkeypatch):
    fz, sc, root = env
    lay(fz, root)
    fz.main("t1")
    authorize(root)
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
    with pytest.raises(SystemExit) as e:
        sc.main()
    assert e.value.code == "confirmation already read"


@pytest.mark.parametrize("cfg", [CFG, BASED], ids=["plain", "har_pooled_base"])
def test_end_to_end_on_toy_universes(env, src, monkeypatch, capsys, cfg):
    fz, sc, root = env
    shutil.copytree(src / "data", root / "data")
    (root / "scripts").mkdir()
    shutil.copy(SCRIPTS / "run_vol.py", root / "scripts" / "run_vol.py")
    lay(fz, root, cfg)
    fz.main("t1")
    authorize(root)
    calls = []
    fits = []
    orig = candidate.features

    def stub(wide, ext, panel, events_path="data/events/events.parquet", market_wide=None):
        calls.append({"tickers": list(wide["aclose"].columns), "events": Path(events_path).name, "market": None if market_wide is None else list(market_wide["aclose"].columns)})
        return orig(wide, ext, panel, events_path, market_wide=market_wide)

    orig_fit = candidate.fit_predict

    def spy(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=None, base_tr=None):
        fits.append({"n_tr": len(X_tr), "n_va": len(X_va), "base_tr": base_tr, "base_va": base_va})
        return orig_fit(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=base_va, base_tr=base_tr)

    real_train = harness.lgb.train
    monkeypatch.setattr(candidate, "features", stub)
    monkeypatch.setattr(candidate, "fit_predict", spy)
    monkeypatch.setattr(harness.lgb, "train", lambda params, *a, **k: real_train(params | {"num_threads": 2}, *a, **k))
    capsys.readouterr()
    sc.main()
    out = capsys.readouterr().out
    conf = root / "runs" / "volrisk" / "confirmation"

    assert calls == [{"tickers": DEV, "events": "events.parquet", "market": None}, {"tickers": HOLD, "events": "holdout_events.parquet", "market": DEV}]
    assert (conf / "lock").is_file() and harness.confirmation_enabled()
    assert len(fits) == 7
    for fit in fits:
        assert len(fit["base_tr"]) == fit["n_tr"] and len(fit["base_va"]) == fit["n_va"]
        assert list(fit["base_tr"].columns) == ["garch", "ewma", "har_pooled"] == list(fit["base_va"].columns)
        assert set(fit["base_tr"].index.get_level_values("ticker")) == set(DEV)
        assert np.isfinite(fit["base_tr"].to_numpy()).all() and np.isfinite(fit["base_va"].to_numpy()).all()
    assert fits[0]["base_tr"] is fits[1]["base_tr"]
    assert set(fits[0]["base_va"].index.get_level_values("ticker")) == set(DEV)
    for fit in fits[1:]:
        assert set(fit["base_va"].index.get_level_values("ticker")) == set(HOLD)
    res = json.loads((conf / "results.json").read_text())
    assert set(res["axes"]) == {"dev50", "holdout", "holdout_folds"}
    assert res["tickers"] == {"dev50": 3, "holdout": 2, "holdout_folds": 2}
    assert res["config_hash"] == load("run_vol", "run_vol.py").config_hash(cfg)
    for ax, folds in [("dev50", ["2022", "pooled"]), ("holdout", ["2022", "pooled"]), ("holdout_folds", ["2017", "2018", "2019", "2020", "2021", "pooled"])]:
        assert set(res["axes"][ax]) == {"cand vs garch", "cand vs har_pooled", "har_pooled"} | {f"{c} vs har_pooled" for c in harness.COLS if c != "har_pooled"}
        for rows in res["axes"][ax].values():
            assert [r["fold"] for r in rows] == folds
        assert np.isfinite(res["axes"][ax]["cand vs garch"][-1]["qlike"])

    files = sorted(p.name for p in conf.glob("forecasts_*.parquet"))
    assert files == sorted(["forecasts_dev50_2022.parquet", "forecasts_holdout_2022.parquet"] + [f"forecasts_holdout_folds_{y}.parquet" for y in harness.FOLD_YEARS])
    assert sorted(res["forecasts_sha256"]) == files
    for fn in files:
        df = pd.read_parquet(conf / fn)
        assert list(df.columns) == ["rv_fwd", "cand"] + harness.COLS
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
    assert out.strip() == md.strip()
    assert "across 3 tickers" in md and "across 2 tickers" in md and "across 50 tickers" not in md

    with pytest.raises(SystemExit) as e:
        sc.main()
    assert e.value.code == "confirmation already read"
