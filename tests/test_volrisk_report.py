import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
sys.path.insert(0, str(root))
import report_calm
from volrisk import harness

YEARS = [2017, 2018, 2019, 2020, 2021]
CALM = [2017, 2018, 2019, 2021]


def make_index(y):
    dates = pd.bdate_range(f"{y}-03-01", periods=30)
    return pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "ticker"])


@pytest.fixture
def toy(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    (tmp_path / "baselines").mkdir()
    for y in YEARS:
        idx = make_index(y)
        rv = np.exp(rng.normal(-8, 0.3, len(idx)))
        base = rv * np.exp(rng.normal(0, 0.2, len(idx)))
        pd.DataFrame({"rv_fwd": rv, "har_cal": base * 1.1, "garch": base * 0.9}, index=idx).to_parquet(tmp_path / "baselines" / f"forecasts_{y}.parquet")
        for name, k in [("ref_t", 1.0), ("bad2020", 3.0 if y == 2020 else 1.0), ("tr", 1.0)]:
            d = tmp_path / "trials" / name
            d.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"rv_fwd": rv, "cand": base * k}, index=idx).to_parquet(d / f"forecasts_{y}.parquet")
    monkeypatch.setattr(report_calm, "runs", tmp_path)
    return tmp_path


def run(trials, ref="ref_t", ref2="har_cal"):
    return report_calm.report(trials, ref, ref2, CALM, 2020)


def frames(tmp, name):
    return {y: pd.read_parquet(tmp / "trials" / name / f"forecasts_{y}.parquet") for y in YEARS}


def test_calm_pools_only_calm_folds(toy):
    _, res = run(["bad2020"])
    fr = frames(toy, "bad2020")
    df = pd.concat([fr[y] for y in CALM])
    assert res["bad2020"]["calm"] == pytest.approx(harness.qlike(df["rv_fwd"], df["cand"]))
    assert res["bad2020"]["calm_vs_ref"]["rel_pct"] == pytest.approx(0.0, abs=1e-9)


def test_regime_is_the_2020_fold(toy):
    _, res = run(["bad2020"])
    df = frames(toy, "bad2020")[2020]
    assert res["bad2020"]["regime"] == pytest.approx(harness.qlike(df["rv_fwd"], df["cand"]))
    assert res["bad2020"]["regime"] == pytest.approx(res["bad2020"]["folds"][2020])
    assert res["bad2020"]["regime_vs_ref"]["rel_pct"] > 5.0


@pytest.mark.parametrize("calm,reg,want", [(2.0, 5.0, "yes"), (2.01, 5.0, "no"), (2.0, 5.01, "no"), (-3.0, 0.0, "yes")])
def test_shortlist_boundaries(calm, reg, want):
    assert report_calm.shortlist(calm, reg) == want


def test_shortlist_column_follows_rule(toy):
    md, res = run(["bad2020", "tr"])
    assert res["bad2020"]["shortlist"] == "no"
    assert res["tr"]["shortlist"] == "yes"
    assert md.count("| yes |") == 2 and md.count("| no |") >= 1


def test_baseline_column_resolves(toy):
    _, res = run(["garch", "har_cal"])
    df = pd.concat([pd.read_parquet(toy / "baselines" / f"forecasts_{y}.parquet") for y in YEARS])
    assert res["garch"]["all"] == pytest.approx(harness.qlike(df["rv_fwd"], df["garch"]))
    assert res["har_cal"]["all_vs_ref2"]["rel_pct"] == pytest.approx(0.0, abs=1e-9)


def test_index_mismatch_raises(toy):
    p = toy / "trials" / "tr" / "forecasts_2019.parquet"
    df = pd.read_parquet(p)
    df.iloc[::-1].to_parquet(p)
    with pytest.raises(ValueError):
        run(["tr"])


def test_json_matches_table(toy, tmp_path, monkeypatch):
    out = tmp_path / "out" / "r.md"
    out.parent.mkdir()
    monkeypatch.setattr(sys, "argv", ["report_calm.py", "--trials", "bad2020", "--ref", "ref_t", "--out", str(out)])
    report_calm.main()
    res = json.loads(out.with_suffix(".json").read_text())["bad2020"]
    line = [l for l in out.read_text().splitlines() if l.startswith("| bad2020")][0]
    assert f"{res['calm']:.4f}" in line and f"{res['regime']:.4f}" in line and f"{res['all']:.4f}" in line
    assert f"{res['regime_vs_ref']['rel_pct']:+.1f}" in line
    assert res["shortlist"] == line.split("|")[-2].strip()
