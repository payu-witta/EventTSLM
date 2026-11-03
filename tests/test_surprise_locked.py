import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from surprise import harness as h
from surprise import locked

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HEAD = "a" * 40
SURPRISE_FILES = ["surprise/harness.py", "surprise/candidate.py", "surprise/text.py", "surprise/locked.py"]
SMALL = ["zero", "mean_exp", "ar_ols", "ridge"]


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Git:
    def __init__(self):
        self.head = HEAD
        self.parent = None
        self.dirty = ""
        self.changed = []
        self.calls = []

    def __call__(self, root, *args):
        self.calls.append(args)
        if args == ("rev-parse", "HEAD"):
            return self.head
        if args == ("rev-parse", "HEAD^"):
            if self.parent is None:
                raise subprocess.CalledProcessError(128, "git")
            return self.parent
        if args == ("status", "--porcelain"):
            return self.dirty
        if args == ("diff", "--name-only", "HEAD^", "HEAD"):
            return "\n".join(self.changed)
        raise AssertionError(args)


def toy(firms=5, first="2019Q1", last="2026Q4", seed=0):
    rng = np.random.default_rng(seed)
    pq = pd.period_range(first, last, freq="Q")
    pe = pd.DatetimeIndex(np.repeat(pq.end_time.normalize().values, firms)).as_unit("ns")
    o = (pe + pd.Timedelta(days=7)).tz_localize("UTC")
    n = len(pe)
    meta = pd.DataFrame({"ticker": np.tile([f"T{i}" for i in range(firms)], len(pq)), "period_end": pe, "origin_ts": o, "announce_ts": o + pd.Timedelta(days=30), "origin": pe + pd.Timedelta(days=7)})
    meta["year"] = pe.year
    meta["qblock"] = (pd.Series(pe.year).astype(str) + "Q" + pd.Series(pe.quarter).astype(str)).to_numpy()
    meta["mean_known"] = rng.normal(0, 0.3, n)
    ar = rng.normal(size=(n, 8)).astype(np.float32)
    fin = rng.normal(size=(n, 8, 3)).astype(np.float32)
    fin[rng.random(fin.shape) < 0.1] = np.nan
    y = 0.5 * ar[:, -1] + 0.3 * rng.normal(size=n)
    return meta, {"ar": ar, "fin": fin, "y_sue": y, "fin_names": ["a", "b", "c"]}


def toy_text(n, d=20, seed=1):
    rng = np.random.default_rng(seed)
    return {"x": rng.normal(size=(n, 8, d)).astype(np.float32), "mask": rng.random((n, 8)) < 0.7, "meta_block": rng.normal(size=(n, 8, 5)).astype(np.float32)}


@pytest.fixture(scope="module")
def mods():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OMP_NUM_THREADS", "8")
        mp.setenv("CUDA_VISIBLE_DEVICES", "")
        yield SimpleNamespace(sc=load("score_locked"), fz=load("freeze_locked"), dry=load("dry_locked"))


@pytest.fixture
def env(tmp_path, monkeypatch, mods):
    for p in SURPRISE_FILES + locked.FIXED:
        f = tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"fake {p}\n")
    git = Git()
    meta, blocks = toy()
    idx = h.window(meta, "2022-01-01", "2026-06-30")
    monkeypatch.setattr(locked, "git", git)
    monkeypatch.setattr(h, "ROOT", tmp_path)
    monkeypatch.setattr(mods.sc, "root", tmp_path)
    monkeypatch.setattr(mods.fz, "root", tmp_path)
    monkeypatch.setattr(locked, "load_universe", lambda r, u, t=False: (blocks, meta, None))
    monkeypatch.setattr(locked, "EXPECTED", {u: locked.counts(meta, idx) for u in locked.UNIVERSES})
    monkeypatch.setattr(locked, "model_names", lambda text: SMALL)
    return SimpleNamespace(root=tmp_path, git=git, sc=mods.sc, fz=mods.fz, dry=mods.dry, meta=meta, blocks=blocks, idx=idx, mp=monkeypatch)


def hashes_path(env):
    return env.root / locked.HASHES


def hashes_sha(env):
    return hashlib.sha256(hashes_path(env).read_bytes()).hexdigest()


def authorize(env, head=HEAD, sha=None):
    p = env.root / "DONOTCOMMIT" / "locked_authorized.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"head={head}\nhashes_sha256={sha or hashes_sha(env)}\n")


def freeze(env):
    env.fz.main()
    authorize(env)


def refusal(env):
    with pytest.raises(SystemExit) as e:
        env.sc.main()
    return str(e.value)


def log_lines(env):
    p = env.root / "DONOTCOMMIT" / "test_access.log"
    return p.read_text().splitlines() if p.exists() else []


def unlock_path(env):
    return env.root / "runs" / "surprise" / "UNLOCK"


def results_path(env):
    return env.root / "runs" / "surprise" / "locked_confirmation" / "results.json"


def test_refusals_come_in_the_registered_order(env):
    root = env.root
    auth = root / "DONOTCOMMIT" / "locked_authorized.txt"
    protocol = root / "DONOTCOMMIT" / "protocol_v3.md"
    assert "is missing" in refusal(env) and "not authorized" in refusal(env)
    auth.parent.mkdir(parents=True, exist_ok=True)
    auth.write_text("go ahead\n")
    assert "lacks the head= and hashes_sha256= lines" in refusal(env)
    auth.write_text(f"head={'b' * 40}\nhashes_sha256={'0' * 64}\n")
    assert refusal(env).startswith("no frozen hashes")
    env.fz.main()
    assert refusal(env) == "authorization head line does not match HEAD"
    auth.write_text(f"head={HEAD}\nhashes_sha256={'0' * 64}\n")
    assert refusal(env) == "authorization hashes_sha256 line does not match hashes.json"
    env.git.head = "c" * 40
    authorize(env, head="c" * 40)
    assert refusal(env).startswith("head mismatch")
    env.git.head = HEAD
    authorize(env)
    env.git.dirty = " M surprise/locked.py"
    original = protocol.read_text()
    protocol.write_text("edited\n")
    results_path(env).parent.mkdir(parents=True)
    results_path(env).write_text("{}\n")
    log = root / "DONOTCOMMIT" / "test_access.log"
    log.write_text("2026-11-03T00:00:00Z\tx.py:1\trefused\n2026-11-03T00:00:01Z\tx.py:2\tgranted\n")
    unlock_path(env).write_text("stale\n")
    assert refusal(env) == "dirty tree"
    env.git.dirty = ""
    assert refusal(env) == "hash mismatch: DONOTCOMMIT/protocol_v3.md"
    protocol.write_text(original)
    assert refusal(env).startswith("already read: runs/surprise/locked_confirmation/results.json")
    results_path(env).unlink()
    assert refusal(env) == "already read: the access log holds a granted line"
    log.unlink()
    assert refusal(env) == "stale runs/surprise/UNLOCK exists"
    assert unlock_path(env).read_text() == "stale\n"
    assert not log.exists()
    unlock_path(env).unlink()
    env.sc.main()
    assert results_path(env).exists()
    assert not unlock_path(env).exists()
    assert len([r for r in log_lines(env) if r.endswith("\tgranted")]) == 2


@pytest.mark.parametrize("name", ["extra_file", "missing_file", "edited_example"])
def test_every_frozen_file_is_hash_checked(env, name):
    freeze(env)
    if name == "extra_file":
        (env.root / "surprise" / "sneaky.py").write_text("x = 1\n")
    elif name == "missing_file":
        (env.root / "data" / "text" / "sp500" / "texts.parquet").unlink()
    else:
        (env.root / "runs" / "surprise" / "core" / "paper" / "examples.npz").write_text("edited\n")
    assert refusal(env).startswith("hash mismatch: ")
    assert not unlock_path(env).exists() and not log_lines(env)


def test_frozen_record_must_match_the_model_set(env):
    freeze(env)
    rec = json.loads(hashes_path(env).read_text())
    rec["quarters"] = rec["quarters"][:-1]
    hashes_path(env).write_text(json.dumps(rec))
    authorize(env)
    assert refusal(env) == "frozen model set or quarters differ from the code"


def test_refused_lines_in_the_access_log_do_not_block(env):
    freeze(env)
    log = env.root / "DONOTCOMMIT" / "test_access.log"
    log.write_text("2026-11-03T00:00:00Z\tx.py:1\trefused\n")
    env.sc.main()
    assert results_path(env).exists()


def test_committed_hashes_file_is_accepted_only_as_the_direct_child(env):
    freeze(env)
    child = "d" * 40
    env.git.head = child
    env.git.parent = HEAD
    env.git.changed = [locked.HASHES, "surprise/locked.py"]
    authorize(env, head=child)
    assert refusal(env).startswith("head mismatch")
    env.git.changed = [locked.HASHES]
    env.git.parent = "e" * 40
    assert refusal(env).startswith("head mismatch")
    env.git.parent = HEAD
    env.sc.main()
    assert results_path(env).exists()


def test_success_writes_outputs_and_second_invocation_refuses(env, capsys):
    freeze(env)
    seen = []
    real = locked.score_universe

    def spy(*a, **k):
        seen.append(unlock_path(env).exists())
        return real(*a, **k)

    env.mp.setattr(locked, "score_universe", spy)
    env.sc.main()
    out = capsys.readouterr().out
    n = locked.counts(env.meta, env.idx)
    assert f"pre-flight sp500: rows {n['rows']} firms {n['firms']} quarters {n['quarters']}" in out
    assert f"pre-flight core: rows {n['rows']} firms {n['firms']} quarters {n['quarters']}" in out
    assert seen == [False, False]
    assert not unlock_path(env).exists()
    rows = log_lines(env)
    assert len(rows) == 2 and all(r.endswith("\tgranted") for r in rows)
    conf = results_path(env).parent
    res = json.loads(results_path(env).read_text())
    assert res["head"] == HEAD and res["quarters"] == locked.QUARTERS
    assert res["hashes_sha256"] == hashes_sha(env)
    assert res["primary"]["universe"] == "sp500" and res["primary"]["p1"] in ("pass", "no pass")
    assert list(res["universes"]) == ["sp500", "core"]
    assert res["universes"]["core"]["tables"]["readings"] == {"p1": None, "p2": None}
    for u, r in res["universes"].items():
        p = conf / f"predictions_{u}.parquet"
        assert r["predictions_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        df = pd.read_parquet(p)
        assert list(df.columns) == ["id", "model", "seed", "y", "pred", "label"]
        assert sorted(df["label"].unique()) == locked.QUARTERS
        assert df["id"].isin(env.idx).all()
        assert df["pred"].abs().max() <= h.CLIP
        assert r["tables"]["models"]["ridge"]["n"] == len(env.idx)
    assert "Core universe: descriptive only" in (conf / "tables.md").read_text()
    assert refusal(env).startswith("already read")
    assert len(log_lines(env)) == 2


def test_unlock_is_removed_after_a_failure_in_scoring(env):
    freeze(env)

    def boom(*a, **k):
        raise RuntimeError("boom")

    env.mp.setattr(locked, "score_universe", boom)
    with pytest.raises(RuntimeError):
        env.sc.main()
    assert not unlock_path(env).exists()
    assert not results_path(env).exists()


def test_unlock_is_removed_when_interrupted_between_universes(env):
    freeze(env)
    real = h.chrono_test
    calls = []

    def flaky(meta, token):
        calls.append(unlock_path(env).exists())
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(meta, token)

    env.mp.setattr(h, "chrono_test", flaky)
    with pytest.raises(KeyboardInterrupt):
        env.sc.main()
    assert calls == [True, True]
    assert not unlock_path(env).exists()
    assert not results_path(env).exists()


def test_unlock_token_is_random_and_fresh(env):
    freeze(env)
    tokens = []
    real = h.chrono_test

    def spy(meta, token):
        tokens.append((token, unlock_path(env).read_text().strip()))
        return real(meta, token)

    env.mp.setattr(h, "chrono_test", spy)
    env.sc.main()
    assert len(tokens) == 2 and tokens[0] == tokens[1]
    assert tokens[0][0] == hashlib.sha256(tokens[0][1].encode()).hexdigest()
    assert len(tokens[0][1]) == 64


def test_preflight_failure_leaves_the_lock_and_log_alone(env):
    freeze(env)
    env.mp.setattr(locked, "EXPECTED", {u: {"rows": 1, "firms": 1, "quarters": 1} for u in locked.UNIVERSES})
    assert refusal(env).startswith("pre-flight failed: sp500 counts")
    assert not unlock_path(env).exists()
    assert not log_lines(env)
    assert not results_path(env).parent.exists()


def test_preflight_fails_on_an_empty_locked_quarter(env):
    freeze(env)
    meta = env.meta[~((env.meta["period_end"] >= "2024-01-01") & (env.meta["period_end"] <= "2024-03-31"))].reset_index(drop=True)
    blocks = {k: (v[env.meta.index.isin(meta.index)] if isinstance(v, np.ndarray) else v) for k, v in env.blocks.items()}
    env.mp.setattr(locked, "load_universe", lambda r, u, t=False: (blocks, meta, None))
    env.mp.setattr(locked, "EXPECTED", {u: locked.counts(meta, h.window(meta, "2022-01-01", "2026-06-30")) for u in locked.UNIVERSES})
    assert refusal(env).startswith("pre-flight failed: sp500: quarter 2024Q1 has 0 target rows")
    assert not log_lines(env)


def test_module_path_check(env):
    real = Path(__file__).resolve().parents[1]
    with pytest.raises(SystemExit, match="module path override"):
        env.sc.check_modules()
    env.mp.setattr(env.sc, "root", real)
    env.mp.setattr(h, "ROOT", real)
    env.sc.check_modules()
    env.mp.setattr(h, "ROOT", real / "elsewhere")
    with pytest.raises(SystemExit, match="module path override"):
        env.sc.check_modules()


def test_scorer_takes_no_arguments(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPTS / "score_locked.py"), "extra"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode != 0 and "no arguments accepted" in p.stderr
    p = subprocess.run([sys.executable, str(SCRIPTS / "freeze_locked.py"), "extra"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode != 0 and "no arguments accepted" in p.stderr


def test_scorer_sets_cpu_threads_at_the_top():
    src = (SCRIPTS / "score_locked.py").read_text()
    head = src.split("import hashlib")[0]
    assert 'os.environ["OMP_NUM_THREADS"] = "8"' in head and 'os.environ["CUDA_VISIBLE_DEVICES"] = ""' in head


def test_freeze_writes_every_key_in_order(env, capsys):
    env.fz.main()
    raw = hashes_path(env).read_text()
    rec = json.loads(raw)
    assert list(rec) == ["head", "written_utc", "files", "model_set", "quarters"]
    assert rec["head"] == HEAD
    assert list(rec["files"]) == locked.frozen_paths(env.root)
    for p, s in rec["files"].items():
        assert s == hashlib.sha256((env.root / p).read_bytes()).hexdigest()
    assert rec["quarters"][0] == "2022Q1" and rec["quarters"][-1] == "2026Q2" and len(rec["quarters"]) == 18
    assert rec["model_set"] == locked.model_set()
    assert capsys.readouterr().out.splitlines()[1:] == [f"head={HEAD}", f"hashes_sha256={hashes_sha(env)}"]


def test_freeze_refuses_dirty_tree_existing_file_and_missing_inputs(env):
    env.git.dirty = "?? new.py"
    with pytest.raises(SystemExit, match="dirty tree"):
        env.fz.main()
    assert not hashes_path(env).exists()
    env.git.dirty = ""
    (env.root / "DONOTCOMMIT" / "freeze_contract.md").unlink()
    with pytest.raises(SystemExit, match="missing inputs: DONOTCOMMIT/freeze_contract.md"):
        env.fz.main()
    (env.root / "DONOTCOMMIT" / "freeze_contract.md").write_text("back\n")
    env.fz.main()
    with pytest.raises(SystemExit, match="already exists"):
        env.fz.main()


def test_frozen_paths_cover_the_protocol_list(tmp_path):
    for p in SURPRISE_FILES:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x\n")
    want = ["scripts/run_surprise.py", "scripts/score_locked.py", "scripts/freeze_locked.py", "scripts/dry_locked.py", "runs/surprise/core/paper/examples.npz", "runs/surprise/core/paper/examples.parquet", "runs/surprise/core/paper/exclusions.json"]
    want += ["runs/surprise/sp500/paper/examples.npz", "runs/surprise/sp500/paper/examples.parquet", "runs/surprise/sp500/paper/exclusions.json", "runs/surprise/sp500/paper/text_bge_c16k_actual.npz"]
    want += ["data/text/sp500/texts.parquet", "data/text/sp500/emb_bge_c16k.npz", "DONOTCOMMIT/protocol_v3.md", "DONOTCOMMIT/freeze_contract.md"] + SURPRISE_FILES
    assert sorted(locked.frozen_paths(tmp_path)) == sorted(want)


def test_model_set_is_the_registered_one():
    assert locked.model_set(False) == {**{m: [0] for m in locked.BASE}, "mlp": [0, 1, 2], "tsmixer": [0, 1, 2]}
    assert locked.model_set(True)["ridge_text"] == [0]
    assert locked.BASE == ["zero", "last", "mean_exp", "consensus_only", "mean8", "ar_ols", "ridge", "lgbm"]
    assert locked.QUARTERS == [f"{y}Q{q}" for y in range(2022, 2027) for q in range(1, 5)][:18]


def test_quarter_jobs_purge_and_never_train_on_the_quarter_or_later():
    meta, _ = toy()
    late = meta.index[(meta["period_end"] == "2021-12-31") & (meta["ticker"] == "T2")][0]
    inside = meta.index[(meta["period_end"] == "2021-12-31") & (meta["ticker"] == "T3")][0]
    meta.loc[late, "announce_ts"] = pd.Timestamp("2022-04-20", tz="UTC")
    meta.loc[inside, "announce_ts"] = pd.Timestamp("2022-04-07", tz="UTC")
    jobs = locked.quarter_jobs(meta, ["2022Q1", "2022Q2"])
    (tr1, va1, l1), (tr2, va2, l2) = jobs
    assert (l1, l2) == ("2022Q1", "2022Q2")
    assert meta["origin_ts"].iloc[va1].min() == pd.Timestamp("2022-04-07", tz="UTC")
    assert late not in tr1 and late in tr2
    assert inside in tr1 and inside in tr2
    for tr, va, label in jobs:
        start = pd.Period(label, freq="Q").start_time
        assert meta["period_end"].iloc[tr].max() < start
        assert (meta["period_end"].iloc[va].dt.to_period("Q") == pd.Period(label, freq="Q")).all()
        assert not set(tr) & set(va)
        assert (meta["announce_ts"].iloc[tr] <= meta["origin_ts"].iloc[va].min()).all()
    assert set(va1) <= set(tr2)


def test_quarter_jobs_restrict_targets_to_the_allowed_rows():
    meta, _ = toy()
    allowed = np.flatnonzero((meta["ticker"] == "T0").to_numpy() & (meta["period_end"] >= "2022-01-01").to_numpy())
    (tr, va, _), = locked.quarter_jobs(meta, ["2022Q3"], allowed)
    assert set(va) <= set(allowed) and len(va) == 1
    assert (meta["period_end"].iloc[tr] < pd.Timestamp("2022-07-01")).all()
    assert len(tr) > len(va)


def test_quarter_jobs_refuse_empty_quarters():
    meta, _ = toy(first="2019Q1", last="2022Q4")
    with pytest.raises(ValueError, match="2023Q1 has 0 target rows"):
        locked.quarter_jobs(meta, ["2023Q1"])
    with pytest.raises(ValueError, match="2019Q1 has 5 target rows and 0 training rows"):
        locked.quarter_jobs(meta, ["2019Q1"])


def test_counts_use_meta_only():
    meta, _ = toy()
    idx = h.window(meta, "2022-01-01", "2026-06-30")
    assert locked.counts(meta, idx) == {"rows": 90, "firms": 5, "quarters": 18}


def test_dry_driver_refuses_locked_quarters(env):
    ledger = env.root / "DONOTCOMMIT" / "trials.tsv"
    env.mp.setattr(env.dry.rs, "LEDGER", ledger)
    env.mp.setattr(h, "chrono_test", lambda *a: pytest.fail("chrono_test was called"))
    for q in ["2022Q1", "2021Q4,2022Q1", "2026Q2", "2030Q1"]:
        with pytest.raises(SystemExit, match="development quarters only"):
            env.dry.main(["--quarters", q])
    with pytest.raises(SystemExit, match="bad quarter label"):
        env.dry.main(["--quarters", "soon"])
    with pytest.raises(SystemExit, match="unknown models"):
        env.dry.main(["--quarters", "2020Q1", "--models", "zero,nonsense"])
    assert not ledger.exists() and not (env.root / "runs" / "surprise" / "locked_dry").exists() and not log_lines(env)


def test_dry_driver_never_mentions_the_guarded_read():
    assert "chrono_test" not in (SCRIPTS / "dry_locked.py").read_text()
    assert "UNLOCK" not in (SCRIPTS / "dry_locked.py").read_text()


def test_dry_driver_scores_development_quarters_and_writes_a_ledger_row(env, capsys):
    ledger = env.root / "DONOTCOMMIT" / "trials.tsv"
    env.mp.setattr(env.dry.rs, "LEDGER", ledger)
    env.mp.setattr(env.dry.rs, "code_hash", lambda: "abc123")
    env.mp.setattr(env.dry, "root", env.root)
    env.mp.setattr(h, "chrono_test", lambda *a: pytest.fail("chrono_test was called"))
    env.mp.setattr(locked, "model_names", lambda text: SMALL + ["ridge_text"])
    env.dry.main(["--quarters", "2020Q1,2020Q2", "--models", ",".join(SMALL)])
    d = next((env.root / "runs" / "surprise" / "locked_dry").iterdir())
    df = pd.read_parquet(d / "predictions.parquet")
    assert sorted(df["label"].unique()) == ["2020Q1", "2020Q2"]
    assert (env.meta["period_end"].iloc[df["id"]] < pd.Timestamp("2022-01-01")).all()
    assert (d / "tables.md").exists() and (d / "results.json").exists()
    rows = [r.split("\t") for r in ledger.read_text().splitlines()]
    assert rows[0][:3] == ["trial", "hypothesis", "code_hash"]
    row = dict(zip(rows[0], rows[1]))
    assert len(rows) == 2 and row["status"] == "diagnostic" and row["code_hash"] == "abc123" and row["trial"] == d.name
    assert not log_lines(env) and not unlock_path(env).exists()
    assert "seconds per model" in capsys.readouterr().out


def stat_meta(firms=12, quarters=12):
    pq = pd.period_range("2020Q1", periods=quarters, freq="Q")
    return pd.DataFrame({"ticker": [f"T{i}" for _ in pq for i in range(firms)], "qblock": [str(q) for q in pq for _ in range(firms)], "year": [q.year for q in pq for _ in range(firms)]})


def mkframe(y, preds):
    parts = []
    for m, p in preds.items():
        for s, v in enumerate(p if isinstance(p, list) else [p]):
            parts.append(pd.DataFrame({"id": np.arange(len(y)), "model": m, "seed": s, "y": y, "pred": v, "label": "2022Q1"}))
    return pd.concat(parts, ignore_index=True)


def test_tables_reproduce_hand_values():
    meta = pd.DataFrame({"ticker": ["A", "B", "A", "B"], "qblock": ["2022Q1", "2022Q1", "2023Q1", "2023Q1"], "year": [2022, 2022, 2023, 2023]})
    y = np.array([1.0, -2.0, 3.0, 0.0])
    f = mkframe(y, {"mean_exp": np.zeros(4), "ridge": np.array([1.0, -1.0, 2.0, 0.0]), "tsmixer": [np.array([0.0, -2.0, 3.0, 1.0]), np.array([2.0, -2.0, 3.0, -1.0])]})
    f = f.sample(frac=1, random_state=0).reset_index(drop=True)
    t = locked.tables(f, meta)
    assert list(t["models"]) == ["mean_exp", "ridge", "tsmixer"]
    me, rd, ts = t["models"]["mean_exp"], t["models"]["ridge"], t["models"]["tsmixer"]
    assert (me["n"], me["firms"], me["quarters"]) == (4, 2, 2)
    assert me["mse"] == pytest.approx(3.5) and me["mae"] == pytest.approx(1.5)
    assert rd["mse"] == pytest.approx(0.5) and rd["mae"] == pytest.approx(0.5)
    assert rd["r2_mean_exp"] == pytest.approx(1 - 0.5 / 3.5) and me["r2_mean_exp"] == 0
    assert me["by_year"] == {"2022": {"n": 2, "mse": 2.5}, "2023": {"n": 2, "mse": 4.5}}
    assert rd["by_year"] == {"2022": {"n": 2, "mse": 0.5}, "2023": {"n": 2, "mse": 0.5}}
    assert ts["mse"] == pytest.approx(0.0) and ts["mae"] == pytest.approx(0.0)
    assert ts["seed_mse"] == {"0": pytest.approx(0.5), "1": pytest.approx(0.5)}
    assert rd["seed_mse"] == {"0": pytest.approx(0.5)}
    assert t["comparisons"]["ridge_vs_mean_exp"]["relative"]["pct"] == pytest.approx(100 * (0.5 - 3.5) / 3.5)
    assert t["comparisons"]["tsmixer_vs_ridge"]["relative"]["pct"] == pytest.approx(-100)
    assert set(t["comparisons"]) == {"ridge_vs_mean_exp", "tsmixer_vs_ridge"}


def test_tables_match_the_harness_statistics_row_by_row():
    meta = stat_meta()
    n = len(meta)
    rng = np.random.default_rng(3)
    y = rng.normal(size=n)
    preds = {"mean_exp": y - 1.3 * rng.normal(size=n), "ar_ols": y - rng.normal(size=n), "ridge": y - rng.normal(size=n), "lgbm": y - rng.normal(size=n), "mlp": [y - rng.normal(size=n), y - rng.normal(size=n)], "tsmixer": [y - rng.normal(size=n), y - rng.normal(size=n)], "ridge_text": y - rng.normal(size=n)}
    f = mkframe(y, preds).sample(frac=1, random_state=1).reset_index(drop=True)
    t = locked.tables(f, meta)
    qb, tk = meta["qblock"].to_numpy(), meta["ticker"].to_numpy()

    def pred(m):
        p = preds[m]
        return np.mean(p, axis=0) if isinstance(p, list) else p

    pairs = [("ridge", "mean_exp"), ("tsmixer", "ridge"), ("ar_ols", "mean_exp"), ("ridge", "ar_ols"), ("tsmixer", "ar_ols"), ("mlp", "ridge"), ("lgbm", "ridge"), ("ridge_text", "ridge")]
    assert list(t["comparisons"]) == [f"{c}_vs_{r}" for c, r in pairs]
    for c, r in pairs:
        ec, er = (y - pred(c)) ** 2, (y - pred(r)) ** 2
        got = t["comparisons"][f"{c}_vs_{r}"]
        assert got["relative"] == h.relative(ec.mean(), er.mean(), ec - er, qb, tk)
        assert got["dm_hac"] == h.dm_hac(ec - er, qb)
        assert got["relative"]["pct"] == pytest.approx(100 * (ec.mean() - er.mean()) / er.mean())
    assert t["models"]["tsmixer"]["mse"] == pytest.approx(((y - pred("tsmixer")) ** 2).mean())
    assert t["models"]["mlp"]["seed_mse"]["1"] == pytest.approx(((y - preds["mlp"][1]) ** 2).mean())


def test_tables_skip_comparisons_whose_models_are_absent():
    meta = stat_meta()
    y = np.random.default_rng(0).normal(size=len(meta))
    t = locked.tables(mkframe(y, {"mean_exp": 0 * y, "ridge": 0.5 * y}), meta)
    assert list(t["comparisons"]) == ["ridge_vs_mean_exp"]
    assert t["readings"]["p2"] is None and t["readings"]["p1"] == "pass"


def test_tables_refuse_models_scored_on_different_rows():
    meta = stat_meta()
    y = np.arange(len(meta), dtype=float)
    f = mkframe(y, {"mean_exp": 0 * y, "ridge": 0 * y})
    f = f[~((f["model"] == "ridge") & (f["id"] == 3))]
    with pytest.raises(ValueError, match="different rows"):
        locked.tables(f, meta)


def p2_case(kind):
    meta = stat_meta()
    n = len(meta)
    rng = np.random.default_rng(7)
    y = rng.normal(size=n)
    er = rng.normal(size=n)
    et = {"adds": 0.5 * er, "direction": 0.995 * er, "loses": 1.5 * er, "null": rng.normal(size=n)}[kind]
    return locked.tables(mkframe(y, {"mean_exp": y - 2 * er, "ridge": y - er, "tsmixer": [y - et]}), meta)


@pytest.mark.parametrize("kind", ["adds", "direction", "null", "loses"])
def test_p2_reading_for_the_four_cases(kind):
    t = p2_case(kind)
    rel = t["comparisons"]["tsmixer_vs_ridge"]["relative"]
    assert t["readings"]["p2"] == locked.READINGS[kind]
    assert t["readings"]["p1"] == "pass"
    lo_hi = [(rel[k]["lo"], rel[k]["hi"]) for k in ("block", "cluster")]
    if kind == "adds":
        assert rel["pct"] <= -3 and all(hi < 0 for lo, hi in lo_hi)
    if kind == "direction":
        assert -3 < rel["pct"] < 0 and all(hi < 0 for lo, hi in lo_hi)
    if kind == "null":
        assert any(lo <= 0 <= hi for lo, hi in lo_hi)
    if kind == "loses":
        assert rel["pct"] >= 3 and all(lo > 0 for lo, hi in lo_hi)


def rel(pct, block, cluster):
    return {"pct": pct, "block": {"lo": block[0], "hi": block[1]}, "cluster": {"lo": cluster[0], "hi": cluster[1]}}


@pytest.mark.parametrize("pct,block,cluster,want", [
    (-3.0, (-5, -1), (-6, -0.5), "adds"),
    (-2.99, (-5, -1), (-6, -0.5), "direction"),
    (-10.0, (-12, -8), (-11, 1), "null"),
    (-10.0, (-1, 2), (-11, -9), "null"),
    (0.5, (-1, 2), (-1, 2), "null"),
    (0.5, (0.1, 0.9), (0.2, 0.8), "direction"),
    (2.99, (1, 4), (1, 4), "direction"),
    (3.0, (1, 4), (1, 4), "loses"),
    (20.0, (10, 30), (5, 35), "loses"),
    (3.0, (-1, 4), (1, 4), "null")
])
def test_p2_reading_thresholds(pct, block, cluster, want):
    assert locked.p2_reading(rel(pct, block, cluster)) == locked.READINGS[want]


def test_p1_reading_needs_three_percent_and_both_intervals():
    assert locked.p1_reading(rel(-3.0, (-5, -1), (-5, -1))) == "pass"
    assert locked.p1_reading(rel(-2.9, (-5, -1), (-5, -1))) == "no pass"
    assert locked.p1_reading(rel(-8.0, (-5, 1), (-5, -1))) == "no pass"
    assert locked.p1_reading(rel(-8.0, (-5, -1), (-5, 0.1))) == "no pass"
    assert locked.p1_reading(rel(4.0, (1, 5), (1, 5))) == "no pass"


def test_render_is_ascii_and_lists_every_model_and_comparison():
    meta = stat_meta()
    y = np.random.default_rng(0).normal(size=len(meta))
    t = locked.tables(mkframe(y, {"mean_exp": 0 * y, "ridge": 0.5 * y, "tsmixer": [0.4 * y, 0.6 * y]}), meta)
    md = locked.render(t, "sp500", "note")
    assert md.isascii()
    for s in ["| mean_exp |", "| ridge |", "| tsmixer |", "tsmixer vs ridge", "ridge vs mean_exp", "Per-seed MSE", "note", "P2 (tsmixer vs ridge): "]:
        assert s in md


def test_score_universe_fits_every_model_per_job():
    meta, blocks = toy(firms=20, first="2016Q1", last="2020Q4")
    jobs = locked.quarter_jobs(meta, ["2019Q4", "2020Q1"])
    text = toy_text(len(meta))
    models = locked.BASE + locked.NEURAL + locked.TEXT
    frame, avg = locked.score_universe("toy", blocks, meta, jobs, models, text, seeds=[0, 1])
    assert list(frame.columns) == ["id", "model", "seed", "y", "pred", "label"]
    n = sum(len(va) for _, va, _ in jobs)
    seeds = frame.groupby("model")["seed"].unique().map(sorted).to_dict()
    assert seeds == {m: [0, 1] if m in locked.NEURAL else [0] for m in models}
    assert (frame.groupby(["model", "seed"]).size() == n).all()
    assert frame["pred"].abs().max() <= h.CLIP
    assert sorted(frame.attrs["secs"]) == sorted(models)
    assert (avg.groupby("model").size() == n).all()
    ts = frame[frame["model"] == "tsmixer"].pivot(index="id", columns="seed", values="pred")
    got = avg[avg["model"] == "tsmixer"].set_index("id")["pred"]
    np.testing.assert_allclose(got.to_numpy(), ts.mean(axis=1).reindex(got.index).to_numpy())
    assert not np.allclose(ts[0], ts[1])
    tr, va, _ = jobs[0]
    direct = h.clip_pred(h.fit_ridge(blocks["ar"][tr], blocks["fin"][tr], meta.iloc[tr], blocks["y_sue"][tr], 0)(blocks["ar"][va], blocks["fin"][va], meta.iloc[va]))
    np.testing.assert_allclose(frame[(frame["model"] == "ridge") & (frame["label"] == "2019Q4")]["pred"].to_numpy(), direct)
    rt = frame[frame["model"] == "ridge_text"]["pred"].to_numpy()
    assert not np.allclose(rt, frame[frame["model"] == "ridge"]["pred"].to_numpy())
    t = locked.tables(frame, meta)
    assert set(t["comparisons"]) == {"ridge_vs_mean_exp", "tsmixer_vs_ridge", "ar_ols_vs_mean_exp", "ridge_vs_ar_ols", "tsmixer_vs_ar_ols", "mlp_vs_ridge", "lgbm_vs_ridge", "ridge_text_vs_ridge"}


def test_score_universe_needs_text_for_ridge_text():
    meta, blocks = toy(firms=20, first="2016Q1", last="2020Q4")
    jobs = locked.quarter_jobs(meta, ["2020Q1"])
    with pytest.raises(ValueError, match="needs the text block"):
        locked.score_universe("toy", blocks, meta, jobs, ["ridge_text"], None)
