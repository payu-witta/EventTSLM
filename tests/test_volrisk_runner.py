import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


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


def run_trial(rv, tmp_path, monkeypatch, name, chain, q, fail=False):
    monkeypatch.setattr(rv, "ledger", tmp_path / "trials.tsv")
    monkeypatch.setattr(rv, "git_head", lambda: "abc1234")
    monkeypatch.setattr(rv, "code_hash", lambda: "c0de")
    seen = {}

    def fake(cmd, **kw):
        seen["cmd"] = cmd
        out = tmp_path / "trials" / name
        if not fail:
            g = mk_rows(q)[-1] | {"rel_pct": -1.5, "lo_pct": -2.0, "hi_pct": -1.0}
            (out / "metrics.json").write_text(json.dumps({"rows": mk_rows(q), "rows_garch": [g], "info": {"2017": {"best_iter": 5}}}))
        return SimpleNamespace(returncode=1 if fail else 0, stdout="", stderr="boom")

    monkeypatch.setattr(rv.subprocess, "run", fake)
    args = SimpleNamespace(name=name, hypothesis="h", folds=[2017, 2018, 2019], seed=0, chain=chain, sets=["params.num_leaves=63", "loss=gamma"])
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
