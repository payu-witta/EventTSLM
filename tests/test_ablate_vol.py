import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ablate_vol
import vol_report
from volrisk import harness

MODELS = ["chronos2", "chronos_bolt", "timesfm", "moirai2", "tirex", "timestral", "exaone"]


def panel_index(n_dates=6, tickers="ABCD"):
    d = pd.bdate_range("2019-01-02", periods=n_dates)
    return pd.MultiIndex.from_product([d, list(tickers)], names=["date", "ticker"])


def test_setups_cover_every_combo_once():
    s = ablate_vol.setups(MODELS, 3)
    assert len(s) == 1 + comb(7, 1) + comb(7, 2) + comb(7, 3) + 1 == 65
    assert s["none"] == [] and s["all"] == sorted(MODELS)
    assert len({tuple(v) for v in s.values()}) == len(s)
    assert all(v == sorted(v) and len(v) <= 3 for k, v in s.items() if k != "all")
    assert len(ablate_vol.setups(MODELS[:3], 3)) == 1 + 3 + 3 + 1


def test_setups_differ_only_by_their_tsfm_columns():
    idx = panel_index()
    base = pd.DataFrame({"lrv5": np.arange(len(idx), dtype=float), "lvix": 1.0}, index=idx)
    blocks = {m: pd.DataFrame({f"{m}_{c}": np.random.default_rng(i).normal(size=len(idx)) for c in ablate_vol.COLS}, index=idx) for i, m in enumerate(["chronos2", "tirex"])}
    a = ablate_vol.design_matrix(base, blocks, "none", [])
    b = ablate_vol.design_matrix(base, blocks, "chronos2+tirex", ["chronos2", "tirex"])
    assert list(a.columns) == ["lrv5", "lvix"]
    assert list(b.columns) == ["lrv5", "lvix"] + [f"{m}_{c}" for m in ["chronos2", "tirex"] for c in ablate_vol.COLS]
    pd.testing.assert_frame_equal(b[a.columns], a)
    assert ablate_vol.design_matrix(base, blocks, "ctl_noise21", []).shape[1] == 23
    shuf = ablate_vol.design_matrix(base, blocks, "ctl_shuffled_tirex", ["tirex"])
    assert list(shuf.columns[2:]) == [f"shuf_tirex_{c}" for c in ablate_vol.COLS]


def test_shuffle_keeps_each_dates_values_but_breaks_the_stock_pairing():
    idx = panel_index(20, "ABCDEFGH")
    block = pd.DataFrame({"chronos2_med": np.arange(len(idx), dtype=float)}, index=idx)
    s = ablate_vol.shuffle_within_date(block, 0)
    for d in idx.get_level_values("date").unique():
        assert sorted(s.xs(d, level="date").iloc[:, 0]) == sorted(block.xs(d, level="date").iloc[:, 0])
    assert (s.to_numpy() != block.to_numpy()).mean() > 0.5
    pd.testing.assert_frame_equal(s, ablate_vol.shuffle_within_date(block, 0))


def test_contrast_matches_the_harness_comparison():
    rng = np.random.default_rng(0)
    idx = panel_index(60, "ABC")
    dates = idx.get_level_values("date").to_numpy()
    rv = rng.gamma(2.0, 1e-3, len(idx))
    f_a, f_b = rv * rng.lognormal(0, 0.3, len(idx)), rv * rng.lognormal(0, 0.5, len(idx))
    mine = vol_report.contrast(dates, harness.qlike_rows(rv, f_a), harness.qlike_rows(rv, f_b))
    ref = harness.compare(dates, rv, f_a, f_b)
    for k in ["rel_pct", "lo_pct", "hi_pct", "dm_t", "dm_p"]:
        assert np.isclose(mine[k], ref[k]), k


def test_spike_view_uses_the_given_thresholds():
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp("2020-01-02"), t) for t in "AABB"], names=["date", "ticker"])
    df = pd.DataFrame({"rv_fwd": [1.0, 3.0, 1.0, 3.0]}, index=idx)
    r = vol_report.spike_view(df, np.array([0.5, 4.0, 2.5, 0.5]), {"A": 2.0, "B": 2.0})
    assert r["spike_rate"] == 0.5 and r["precision"] == 0.5 and r["recall"] == 0.5


def test_controls_and_boosted_arm():
    c = ablate_vol.controls(MODELS)
    assert {f"ctl_shuffled_{m}" for m in MODELS} <= set(c) and {"ctl_noise3", "ctl_noise6", "ctl_noise21", "ctl_aa_none", "ctl_harclassic", "ctl_random_chronos2"} <= set(c)
    b = ablate_vol.boosted_arm(MODELS)
    assert len(b) == 1 + 7 + 1 and b["hc_all"] == sorted(MODELS)
    assert ablate_vol.config_for("hc_tirex")["base"] == "har_cal" and ablate_vol.config_for("hc_tirex")["loss"] == "gamma"
    assert ablate_vol.config_for("tirex")["base"] is None


def test_holm_matches_textbook_example():
    adj = vol_report.holm([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_one_sided_p():
    assert vol_report.one_sided(-2.0, 0.04) == 0.02 and vol_report.one_sided(2.0, 0.04) == 0.98


def test_zero_shot_calibration_uses_training_fit_rows_only():
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2017-01-02", "2020-12-31"), list("AB")], names=["date", "ticker"])
    dates = idx.get_level_values("date")
    raw, rv = rng.gamma(2.0, 1e-3, len(idx)), rng.gamma(2.0, 1e-3, len(idx))
    tr, va = (dates.year < 2020), (dates.year == 2020)
    out = vol_report.calibrated_zero_shot(raw, rv, dates, [(2020, tr, va)])
    fit, tail = harness.inner_split(dates[tr], dates.unique().sort_values())
    c = harness.calibrate(rv[np.flatnonzero(tr)[fit]], raw[np.flatnonzero(tr)[fit]])
    np.testing.assert_allclose(out[va], c * raw[va])
    assert np.isnan(out[tr]).all()
    # changing validation targets or the early-stopping tail must not move the forecast
    rv2 = rv.copy()
    rv2[va] *= 50
    rv2[np.flatnonzero(tr)[tail]] *= 50
    np.testing.assert_array_equal(vol_report.calibrated_zero_shot(raw, rv2, dates, [(2020, tr, va)]), out)


def test_dev_panel_drops_every_target_ending_in_the_locked_period():
    d = pd.bdate_range("2021-12-20", "2022-01-14")
    panel = pd.DataFrame({"tend": d + pd.offsets.BDay(harness.H)}, index=pd.MultiIndex.from_product([d, ["A"]], names=["date", "ticker"]).droplevel(1))
    dev = harness.dev_panel(panel)
    assert (dev["tend"] < pd.Timestamp(harness.DEV_END)).all()
    assert len(dev) == (panel["tend"] < pd.Timestamp(harness.DEV_END)).sum() > 0
