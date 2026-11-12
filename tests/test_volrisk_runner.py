import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pipeline.data import sessions
from volrisk import harness


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def rv(tmp_path, monkeypatch):
    mod = load("run_vol", "run_vol.py")
    monkeypatch.setattr(mod, "runs", tmp_path)
    return mod


def mk_rows(q, n=100):
    rows = [{"fold": str(y), "n_rows": n, "qlike": v} for y, v in zip([2017, 2018, 2019], q)]
    pooled = sum(q) / len(q)
    return rows + [{"fold": "pooled", "n_rows": 3 * n, "qlike": pooled, "lo_pct": -1.0, "hi_pct": 1.0}]


def test_parse_sets_json_and_raw_string(rv):
    got = rv.parse_sets(["params.num_leaves=63", "groups.vix=false", "params.lambda_l2=0.5", "loss=gamma", "avg_with=[\"garch\"]", "note=a=b"])
    assert got == {"params.num_leaves": 63, "groups.vix": False, "params.lambda_l2": 0.5, "loss": "gamma", "avg_with": ["garch"], "note": "a=b"}
    assert isinstance(got["params.num_leaves"], int)


def test_config_round_trip_and_hash(rv, tmp_path):
    o = rv.parse_sets(["params.num_leaves=63", "groups.vix=false", "loss=gamma"])
    cfg = rv.candidate.merge(rv.candidate.CONFIG, o)
    assert cfg["params"]["num_leaves"] == 63 and cfg["groups"] == rv.candidate.CONFIG["groups"] | {"vix": False} and cfg["loss"] == "gamma"
    assert rv.candidate.CONFIG["loss"] == "l2" and rv.candidate.CONFIG["params"]["num_leaves"] == 31
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg, indent=2))
    assert json.loads(path.read_text()) == cfg
    assert rv.config_hash(json.loads(path.read_text())) == rv.config_hash(cfg)
    assert rv.config_hash(cfg) != rv.config_hash(rv.candidate.CONFIG)
    assert len(rv.config_hash(cfg)) == 12


def test_keep_rule_per_chain(rv):
    ok, first = rv.judge(mk_rows([0.50, 0.50, 0.50]), "agent", "a1", {"loss": "l2"})
    assert ok and first
    ok, first = rv.judge(mk_rows([0.60, 0.60, 0.60]), "random", "r1", {"loss": "gamma"})
    assert ok and first
    ok, first = rv.judge(mk_rows([0.55, 0.55, 0.55]), "random", "r2", {"loss": "l2"})
    assert ok and not first
    ok, _ = rv.judge(mk_rows([0.55, 0.55, 0.55]), "agent", "a2", {})
    assert not ok
    ok, _ = rv.judge(mk_rows([0.4995, 0.4995, 0.4995]), "agent", "a3", {})
    assert not ok
    ok, _ = rv.judge(mk_rows([0.49, 0.49, 0.51]), "agent", "a4", {"groups.vix": False})
    assert ok
    ok, _ = rv.judge(mk_rows([0.40, 0.52, 0.52]), "agent", "a5", {})
    assert not ok
    ok, _ = rv.judge(mk_rows([0.40, 0.40, 0.52]), "agent", "a6", {"params.num_leaves": 15})
    assert ok
    inc = json.loads((rv.runs / "incumbent_agent.json").read_text())
    assert inc["name"] == "a6" and inc["overrides"] == {"params.num_leaves": 15} and inc["chain"] == "agent"
    assert json.loads((rv.runs / "incumbent_random.json").read_text())["name"] == "r2"


def test_keep_rule_allows_one_worse_fold_only(rv):
    rv.judge(mk_rows([0.50, 0.50, 0.50]), "c", "c0", {})
    ok, _ = rv.judge(mk_rows([0.30, 0.30, 0.51]), "c", "c1", {})
    assert ok
    ok, _ = rv.judge(mk_rows([0.20, 0.31, 0.52]), "c", "c2", {})
    assert not ok


def test_ledger_header_once_and_column_count(rv, tmp_path):
    path = tmp_path / "sub" / "trials.tsv"
    row = {k: "x y" if k == "note" else "1" for k in rv.LEDGER_COLS}
    row["note"] = "line one\nline two\tend"
    rv.append_ledger(path, row)
    rv.append_ledger(path, row)
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    assert lines[0].split("\t") == rv.LEDGER_COLS
    assert all(len(s.split("\t")) == len(rv.LEDGER_COLS) for s in lines)
    assert lines[1].split("\t")[-1] == "line one line two end"


def test_info_note(rv):
    assert rv.info_note({"2017": {"best_iter": 412}, "2018": {"alpha": 10.0}}) == "2017:best_iter=412,2018:alpha=10.0"


def test_table_header_names_the_reference(rv):
    rows = [{"fold": "pooled", "n_rows": 1, "n_dates": 1} | {k: 0.5 for k in rv.STAT_KEYS}]
    assert "rel_pct vs garch" in rv.table_md(rows, "garch")
    assert "rel_pct vs har_pooled" in rv.table_md(rows)


def test_random_draw_deterministic_and_valid():
    rs = load("random_search", "random_search.py")
    a = rs.draw(40)
    assert a == rs.draw(40)
    assert a[:5] == rs.draw(5)
    assert a != rs.draw(40, seed=1)
    for o in a:
        assert sum(o[f"groups.{g}"] for g in rs.GROUPS) >= 2
        assert o["loss"] in ["l2", "gamma"]
        assert set(o) == {"loss"} | {f"groups.{g}" for g in rs.GROUPS} | {f"extras.{e}" for e in rs.EXTRAS} | set(rs.GRID)
        for k, v in rs.GRID.items():
            assert o[k] in v
        json.dumps(o)
    assert len({json.dumps(o, sort_keys=True) for o in a}) == len(a)


def test_random_draw_covers_each_grid_value():
    rs = load("random_search", "random_search.py")
    a = rs.draw(200)
    for k, v in rs.GRID.items():
        assert {o[k] for o in a} == set(v)
    assert {o["loss"] for o in a} == {"l2", "gamma"}
    assert {o["extras.to_er_est"] for o in a} == {True, False}


def test_random_search_dry_run_writes_configs(tmp_path, monkeypatch):
    rs = load("random_search", "random_search.py")
    monkeypatch.setattr(rs, "root", tmp_path)
    monkeypatch.setattr(rs.sys, "argv", ["random_search.py", "--n", "3", "--dry-run"])
    called = []
    monkeypatch.setattr(rs.subprocess, "run", lambda *a, **k: called.append(a))
    rs.main()
    cfgs = json.loads((tmp_path / "runs" / "volrisk" / "random_configs.json").read_text())
    assert [c["name"] for c in cfgs] == ["r001", "r002", "r003"]
    assert [c["overrides"] for c in cfgs] == rs.draw(3)
    assert not called


def run_trial(rv, tmp_path, monkeypatch, name, chain, q, fail=False, suf="", timeout=None, kws=None):
    monkeypatch.setattr(rv, "ledger", tmp_path / "trials.tsv")
    monkeypatch.setattr(rv, "git_head", lambda: "abc1234")
    monkeypatch.setattr(rv, "code_hash", lambda: "c0de")
    seen = {}

    def fake(cmd, **kw):
        seen["cmd"] = cmd
        if kws is not None:
            kws.append(kw)
        out = tmp_path / f"trials{suf}" / name
        if not fail:
            g = mk_rows(q)[-1] | {"rel_pct": -1.5, "lo_pct": -2.0, "hi_pct": -1.0}
            (out / "metrics.json").write_text(json.dumps({"rows": mk_rows(q), "rows_garch": [g], "info": {"2017": {"best_iter": 5}}}))
        return SimpleNamespace(returncode=1 if fail else 0, stdout="", stderr="boom")

    monkeypatch.setattr(rv.subprocess, "run", fake)
    args = SimpleNamespace(name=name, hypothesis="h", folds=[2017, 2018, 2019], seed=0, chain=chain, sets=["params.num_leaves=63", "loss=gamma"], timeout=timeout or rv.TIMEOUT)
    rv.cmd_trial(args)
    return seen["cmd"], [r.split("\t") for r in (tmp_path / "trials.tsv").read_text().splitlines()]


def test_trial_writes_config_and_ledger_note(rv, tmp_path, monkeypatch):
    cmd, tsv = run_trial(rv, tmp_path, monkeypatch, "t1", "agent", [0.5, 0.5, 0.5])
    cfg = json.loads((tmp_path / "trials" / "t1" / "config.json").read_text())
    assert cfg["params"]["num_leaves"] == 63 and cfg["loss"] == "gamma"
    assert cmd[cmd.index("--config") + 1] == str(tmp_path / "trials" / "t1" / "config.json")
    row = dict(zip(tsv[0], tsv[1]))
    assert row["status"] == "keep" and row["config_hash"] == rv.config_hash(cfg)
    assert "chain=agent" in row["note"] and "vs_garch=-1.50 [-2.00,-1.00]" in row["note"] and "info=2017:best_iter=5" in row["note"]
    inc = json.loads((tmp_path / "incumbent_agent.json").read_text())
    assert inc["overrides"] == {"params.num_leaves": 63, "loss": "gamma"}


def test_trial_timeout_reaches_child_and_note(rv, tmp_path, monkeypatch):
    kws = []
    _, tsv = run_trial(rv, tmp_path, monkeypatch, "t1", "agent", [0.5, 0.5, 0.5], timeout=900, kws=kws)
    assert kws[0]["timeout"] == 900
    assert dict(zip(tsv[0], tsv[1]))["note"].endswith(" timeout=900")
    kws = []
    _, tsv = run_trial(rv, tmp_path, monkeypatch, "t2", "agent", [0.5, 0.5, 0.5], kws=kws)
    assert kws[0]["timeout"] == rv.TIMEOUT
    assert "timeout=" not in dict(zip(tsv[0], tsv[2]))["note"]


def test_trial_timeout_expiry_is_logged_with_the_value(rv, tmp_path, monkeypatch):
    monkeypatch.setattr(rv, "ledger", tmp_path / "trials.tsv")
    monkeypatch.setattr(rv, "git_head", lambda: "abc1234")
    monkeypatch.setattr(rv, "code_hash", lambda: "c0de")

    def fake(cmd, **kw):
        raise rv.subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(rv.subprocess, "run", fake)
    rv.cmd_trial(SimpleNamespace(name="t1", hypothesis="h", folds=[2017], seed=0, chain="agent", sets=[], timeout=1200))
    assert (tmp_path / "trials" / "t1" / "crash.log").read_text() == "timeout after 1200 s"
    tsv = [r.split("\t") for r in (tmp_path / "trials.tsv").read_text().splitlines()]
    row = dict(zip(tsv[0], tsv[1]))
    assert row["status"] == "crash" and row["note"].endswith(" timeout=1200")


def test_trial_crash_is_logged_without_touching_incumbent(rv, tmp_path, monkeypatch):
    _, tsv = run_trial(rv, tmp_path, monkeypatch, "t2", "random", [0.5, 0.5, 0.5], fail=True)
    row = dict(zip(tsv[0], tsv[1]))
    assert row["status"] == "crash" and "chain=random" in row["note"]
    assert (tmp_path / "trials" / "t2" / "crash.log").read_text() == "boom"
    assert not (tmp_path / "incumbent_random.json").exists()


def test_random_draws_merge_into_real_config(rv):
    rs = load("random_search", "random_search.py")
    for o in rs.draw(30):
        cfg = rv.candidate.merge(rv.candidate.CONFIG, o)
        assert len(rv.candidate.columns(cfg)) >= 2


def test_v3_draw_deterministic_and_registered():
    rs = load("random_search", "random_search.py")
    a = rs.draw(60, 2027, "v3")
    assert a == rs.draw(60, 2027, "v3")
    assert a != rs.draw(60, 2026, "v3")
    for o in a:
        assert o["loss"] == "gamma"
        assert o["base"] in [None, "garch", "ewma", "har_pooled"]
        assert isinstance(o["base_feature"], bool) and o["blend_with"] in [None, "garch"]
        assert "extras.ticker_id" not in o
        assert {k for k in o if k.startswith("extras.")} == {"extras.semivar", "extras.quarticity", "extras.to_er_est"}
        assert sum(o[f"groups.{g}"] for g in rs.GROUPS) >= 2
        assert o["params.num_leaves"] in [7, 15, 31, 63]
        for k, v in rs.GRID3.items():
            assert o[k] in v
        json.dumps(o)
    assert {o["base"] for o in a} == {None, "garch", "ewma", "har_pooled"}
    assert {o["blend_with"] for o in a} == {None, "garch"}


def test_v3_draw_merges_and_round_trips(rv, tmp_path):
    rs = load("random_search", "random_search.py")
    for o in rs.draw(30, 2027, "v3"):
        cfg = rv.candidate.merge(rv.candidate.CONFIG, o)
        assert cfg["base"] == o["base"] and cfg["blend_with"] == o["blend_with"] and cfg["loss"] == "gamma"
        path = tmp_path / "config.json"
        path.write_text(json.dumps(cfg))
        assert json.loads(path.read_text()) == cfg
        assert rv.parse_sets([f"{k}={json.dumps(v)}" for k, v in o.items()]) == o


def test_v3_dry_run_names_and_file(tmp_path, monkeypatch):
    rs = load("random_search", "random_search.py")
    monkeypatch.setattr(rs, "root", tmp_path)
    monkeypatch.setattr(rs.sys, "argv", ["random_search.py", "--grid", "v3", "--seed", "2027", "--chain", "random3", "--prefix", "q", "--n", "3", "--dry-run"])
    rs.main()
    cfgs = json.loads((tmp_path / "runs" / "volrisk" / "random_configs_v3.json").read_text())
    assert [c["name"] for c in cfgs] == ["q001", "q002", "q003"]
    assert [c["overrides"] for c in cfgs] == rs.draw(3, 2027, "v3")


def test_v3_search_passes_chain_to_runner(tmp_path, monkeypatch):
    rs = load("random_search", "random_search.py")
    monkeypatch.setattr(rs, "root", tmp_path)
    monkeypatch.setattr(rs.sys, "argv", ["random_search.py", "--grid", "v3", "--chain", "random3", "--prefix", "q", "--n", "2"])
    cmds = []
    monkeypatch.setattr(rs.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or SimpleNamespace(returncode=0))
    rs.main()
    assert len(cmds) == 2
    c = cmds[0]
    assert c[c.index("--name") + 1] == "q001" and c[c.index("--chain") + 1] == "random3"
    assert any(x.startswith("base=") for x in c) and "loss=\"gamma\"" in c


def test_nested_pass_rule(rv):
    def rows(rel, hi):
        r = [{"fold": str(y), "rel_pct": v} for y, v in zip(range(2017, 2022), rel)]
        return r + [{"fold": "pooled", "rel_pct": sum(rel) / 5, "hi_pct": hi}]

    assert rv.nested_pass(rows([0] * 5, -1.0), rows([-1, -1, -1, -1, 2], -0.5)) == (4, True)
    assert rv.nested_pass(rows([0] * 5, -1.0), rows([-1, -1, -1, 1, 2], -0.5)) == (3, False)
    assert rv.nested_pass(rows([0] * 5, -1.0), rows([-1] * 5, 0.2)) == (5, False)
    assert rv.nested_pass(rows([0] * 5, 0.1), rows([-1] * 5, -0.5)) == (5, False)


def frame(idx, cols):
    return pd.DataFrame({c: np.linspace(0.5, 2, len(idx)) for c in cols}, index=idx)


def small_panel():
    idx = pd.MultiIndex.from_product([pd.date_range("2017-01-02", periods=3), ["A", "B"]], names=["date", "ticker"])
    tr = np.array([True] * 4 + [False] * 2)
    return pd.DataFrame({"x": range(6)}, index=idx), tr, ~tr


def test_bases_writes_cache_and_logs(rv, tmp_path, monkeypatch):
    panel, tr, va = small_panel()

    def fake(wide, p, train, val, X=None):
        harness.garch_bad.append((2017, "B"))
        return frame(p.index[train], ["garch", "ewma", "har_pooled"]), frame(p.index[val], ["garch", "ewma", "har_pooled"])

    monkeypatch.setattr(harness, "bases", fake, raising=False)
    monkeypatch.setattr(harness, "garch_bad", [])
    monkeypatch.setattr(harness, "folds", lambda p: [(2017, tr, va)])
    monkeypatch.setattr(rv, "load", lambda: (None, panel, None))
    monkeypatch.setattr(rv.candidate, "features", lambda *a, **k: None)
    rv.cmd_bases(SimpleNamespace(folds=[2017]))
    assert len(pd.read_parquet(tmp_path / "bases" / "train_2017.parquet")) == 4
    assert len(pd.read_parquet(tmp_path / "bases" / "val_2017.parquet")) == 2
    assert (tmp_path / "bases" / "garch_log.txt").read_text() == "2017 B\n"


def test_load_bases_cache_missing_and_fallback(rv, tmp_path):
    panel, tr, va = small_panel()
    idx = panel.index
    cfg = {"base": "garch", "blend_with": None}
    with pytest.raises(FileNotFoundError, match="bases subcommand"):
        rv.load_bases(2017, panel, tr, va, cfg)
    with pytest.raises(FileNotFoundError):
        rv.load_bases(2017, panel, tr, va, {"base": None, "blend_with": "garch"})
    (tmp_path / "baselines").mkdir()
    frame(idx[va], ["har_pooled", "garch", "ewma"]).assign(rv_fwd=1.0).to_parquet(tmp_path / "baselines" / "forecasts_2017.parquet")
    b_tr, b_va = rv.load_bases(2017, panel, tr, va, {"base": None, "blend_with": None})
    assert b_tr is None and list(b_va.columns) == ["har_pooled", "garch"] and len(b_va) == 2
    (tmp_path / "bases").mkdir()
    frame(idx[tr], ["garch", "ewma", "har_pooled"]).to_parquet(tmp_path / "bases" / "train_2017.parquet")
    frame(idx[va], ["garch", "ewma", "har_pooled"]).to_parquet(tmp_path / "bases" / "val_2017.parquet")
    b_tr, b_va = rv.load_bases(2017, panel, tr, va, cfg)
    assert b_tr.index.equals(idx[tr]) and b_va.index.equals(idx[va])


def nested_args(**kw):
    return SimpleNamespace(**({"name": "n1", "hypothesis": "h", "folds": [2018], "seed": 0, "sets": []} | kw))


def test_nested_refuses_existing_folder_and_missing_bases(rv, tmp_path, monkeypatch):
    monkeypatch.setenv("VOLRISK_HOLDOUT_DEV", "0")
    monkeypatch.setattr(rv, "load", lambda: pytest.fail("loaded data before the checks"))
    (tmp_path / "nested_holdout" / "n1").mkdir(parents=True)
    with pytest.raises(SystemExit, match="exists"):
        rv.cmd_nested(nested_args())
    with pytest.raises(FileNotFoundError, match="bases subcommand"):
        rv.cmd_nested(nested_args(name="n2"))
    assert not (tmp_path / "nested_holdout" / "n2").exists()


def toy_wide(tickers, seed):
    idx = sessions("2015-01-02", "2018-12-31")
    close = pd.DataFrame(100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, (len(idx), len(tickers))), axis=0)), index=idx, columns=tickers)
    return {"aclose": close, "close": close}


def test_nested_flow_with_stubs(rv, tmp_path, monkeypatch):
    monkeypatch.setenv("VOLRISK_HOLDOUT_DEV", "0")
    wide, wide_h = toy_wide(["AAA", "BBB", "CCC"], 0), toy_wide(["HHH", "III"], 1)
    panel, panel_h = harness.build_panel(wide), harness.build_panel(wide_h)
    tr50 = harness.folds(panel, [2018])[0][1]
    (tmp_path / "bases").mkdir()
    frame(panel.index[tr50], ["garch", "ewma", "har_pooled"]).to_parquet(tmp_path / "bases" / "train_2018.parquet")
    calls = {}

    def baselines(w, p, train, val):
        return pd.DataFrame({c: p["rv5"].to_numpy()[val] * (1 + i / 10) + 1e-4 for i, c in enumerate(harness.COLS)}, index=p.index[val])

    def holdout(path, index):
        assert index.equals(wide["close"].index) and Path(path).name == "raw.parquet"
        assert harness.os.environ["VOLRISK_HOLDOUT_DEV"] == "1"
        return wide_h

    def feats(w, ext, p, events, market_wide=None):
        calls.setdefault("events", []).append((Path(events).name, market_wide is wide))
        return p[["lrv1", "lrv5", "lrv22"]]

    def fit(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=None, base_tr=None):
        calls["fit"] = (len(X_tr), len(X_va), list(X_va.index.get_level_values("ticker").unique()), len(base_tr), len(base_va))
        return np.full(len(X_va), 0.02), {"best_iter": 7}

    monkeypatch.setattr(harness, "load_holdout_dev", holdout)
    monkeypatch.setattr(harness, "run_baselines", baselines)
    monkeypatch.setattr(harness, "bases", lambda w, p, train, val: (None, frame(p.index[val], ["garch", "ewma", "har_pooled"])), raising=False)
    monkeypatch.setattr(rv, "load", lambda: (wide, panel, None))
    monkeypatch.setattr(rv, "ledger", tmp_path / "trials.tsv")
    monkeypatch.setattr(rv, "git_head", lambda: "abc1234")
    monkeypatch.setattr(rv, "code_hash", lambda: "c0de")
    monkeypatch.setattr(rv, "candidate", SimpleNamespace(CONFIG=rv.candidate.CONFIG, merge=rv.candidate.merge, columns=lambda cfg: ["lrv1", "lrv5", "lrv22"], features=feats, fit_predict=fit))
    rv.cmd_nested(nested_args(sets=["params.num_leaves=7"]))
    out = tmp_path / "nested_holdout" / "n1"
    df = pd.read_parquet(out / "forecasts_2018.parquet")
    assert list(df.columns) == ["rv_fwd", "cand"] + harness.COLS
    assert set(df.index.get_level_values("ticker")) == {"HHH", "III"} and (df.index.get_level_values("date").year == 2018).all()
    assert (df["lgb_har"] > 0).all() and np.isfinite(df.to_numpy()).all()
    n_tr = int(tr50.sum())
    assert calls["fit"] == (n_tr, len(df), ["HHH", "III"], n_tr, len(df))
    assert calls["events"] == [("events.parquet", False), ("holdout_events.parquet", True)]
    assert json.loads((out / "config.json").read_text())["params"]["num_leaves"] == 7
    m = json.loads((out / "metrics.json").read_text())
    assert m["pass"] is False and m["info"] == {"2018": {"best_iter": 7}} and len(m["rows_garch"]) == 2
    md = (out / "table.md").read_text()
    assert "## vs garch" in md and "cross-sectional generalization only" in md
    tsv = [r.split("\t") for r in (tmp_path / "trials.tsv").read_text().splitlines()]
    row = dict(zip(tsv[0], tsv[1]))
    assert row["trial"] == "n1" and row["status"] == "nested" and "chain=nested_holdout" in row["note"] and "pass=false" in row["note"]
    with pytest.raises(SystemExit):
        rv.cmd_nested(nested_args())


def test_baselines_writes_har_cal_row_when_run_baselines_returns_eight_columns(rv, tmp_path, monkeypatch):
    dates = pd.date_range("2017-01-02", periods=80)
    idx = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "ticker"])
    rng = np.random.default_rng(0)
    panel = pd.DataFrame({"rv_fwd": rng.uniform(1e-4, 2e-3, len(idx))}, index=idx)
    tr = np.arange(len(idx)) < 100
    marker = object()
    seen = {}

    def baselines(wide, p, train, val, X=None):
        seen["X"] = X
        cols = harness.COLS + ["har_cal"]
        return pd.DataFrame({c: p["rv_fwd"].to_numpy()[val] * rng.lognormal(0, 0.3, val.sum()) + 1e-4 for c in cols}, index=p.index[val])

    monkeypatch.setattr(harness, "run_baselines", baselines)
    monkeypatch.setattr(harness, "folds", lambda p: [(2017, tr, ~tr)])
    monkeypatch.setattr(rv, "load", lambda: (None, panel, None))
    monkeypatch.setattr(rv, "candidate", SimpleNamespace(CONFIG=rv.candidate.CONFIG, features=lambda w, ext, p, events: marker))
    monkeypatch.setattr(rv, "ledger", tmp_path / "trials.tsv")
    monkeypatch.setattr(rv, "git_head", lambda: "abc1234")
    monkeypatch.setattr(rv, "code_hash", lambda: "c0de")
    rv.cmd_baselines(SimpleNamespace(folds=[2017], note="n1"))
    assert seen["X"] is marker
    out = tmp_path / "baselines"
    assert list(pd.read_parquet(out / "forecasts_2017.parquet").columns) == ["rv_fwd"] + harness.COLS + ["har_cal"]
    assert list(json.loads((out / "metrics.json").read_text())) == harness.COLS + ["har_cal"]
    assert "## har_cal" in (out / "table.md").read_text()
    tsv = [r.split("\t") for r in (tmp_path / "trials.tsv").read_text().splitlines()]
    rows = {r[0]: dict(zip(tsv[0], r)) for r in tsv[1:]}
    assert list(rows) == ["baseline_" + c for c in harness.COLS + ["har_cal"]]
    assert rows["baseline_har_cal"]["status"] == "baseline" and rows["baseline_har_cal"]["note"].endswith(" n1")
    assert rows["baseline_har_cal"]["interval"] != "NA" and rows["baseline_har_pooled"]["interval"] == "NA"


@pytest.fixture
def h22(monkeypatch):
    monkeypatch.setenv("VOLRISK_H", "22")
    importlib.reload(harness)
    yield
    monkeypatch.delenv("VOLRISK_H")
    importlib.reload(harness)


def names(path):
    return sorted(p.name for p in path.iterdir())


def test_h5_paths_and_note_have_no_suffix(rv, tmp_path, monkeypatch):
    assert harness.H == 5 and harness.HSUF == ""
    _, tsv = run_trial(rv, tmp_path, monkeypatch, "t1", "agent", [0.5, 0.5, 0.5])
    assert names(tmp_path) == ["incumbent_agent.json", "trials", "trials.tsv"]
    assert " h=" not in dict(zip(tsv[0], tsv[1]))["note"]


def test_h22_paths_and_note_carry_suffix(h22, rv, tmp_path, monkeypatch):
    assert harness.H == 22 and harness.HSUF == "_h22" and rv.harness.HSUF == "_h22"
    cmd, tsv = run_trial(rv, tmp_path, monkeypatch, "t1", "agent", [0.5, 0.5, 0.5], suf="_h22")
    assert names(tmp_path) == ["incumbent_agent_h22.json", "trials.tsv", "trials_h22"]
    assert (tmp_path / "trials_h22" / "t1" / "config.json").exists()
    row = dict(zip(tsv[0], tsv[1]))
    assert row["note"].endswith(" h=22") and row["status"] == "keep"
    _, tsv = run_trial(rv, tmp_path, monkeypatch, "t2", "agent", [0.5, 0.5, 0.5], fail=True, suf="_h22")
    row = dict(zip(tsv[0], tsv[2]))
    assert row["status"] == "crash" and "runs/volrisk/trials_h22/t2/crash.log" in row["note"] and row["note"].endswith(" h=22")


def test_h22_ledger_note_on_every_row(h22, rv, tmp_path):
    path = tmp_path / "trials.tsv"
    rv.append_ledger(path, {k: "x" for k in rv.LEDGER_COLS})
    assert path.read_text().splitlines()[1].split("\t")[-1] == "x h=22"


def test_h22_bases_and_nested_use_suffixed_dirs(h22, rv, tmp_path, monkeypatch):
    panel, tr, va = small_panel()
    monkeypatch.setattr(harness, "bases", lambda w, p, train, val, X=None: (frame(p.index[train], ["garch", "ewma", "har_pooled"]), frame(p.index[val], ["garch", "ewma", "har_pooled"])), raising=False)
    monkeypatch.setattr(harness, "folds", lambda p: [(2017, tr, va)])
    monkeypatch.setattr(rv, "load", lambda: (None, panel, None))
    monkeypatch.setattr(rv.candidate, "features", lambda *a, **k: None)
    rv.cmd_bases(SimpleNamespace(folds=[2017]))
    assert names(tmp_path) == ["bases_h22"]
    b_tr, b_va = rv.load_bases(2017, panel, tr, va, {"base": "garch", "blend_with": None})
    assert len(b_tr) == 4 and len(b_va) == 2
    monkeypatch.setenv("VOLRISK_HOLDOUT_DEV", "0")
    monkeypatch.setattr(rv, "load", lambda: pytest.fail("loaded data before the checks"))
    (tmp_path / "nested_holdout_h22" / "n1").mkdir(parents=True)
    with pytest.raises(SystemExit, match="nested_holdout_h22"):
        rv.cmd_nested(nested_args())
    with pytest.raises(FileNotFoundError, match="bases_h22"):
        rv.cmd_nested(nested_args(name="n2"))
