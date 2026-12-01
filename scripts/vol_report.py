"""Score the phase 2 ablation grid written by scripts/ablate_vol.py, with the rules fixed in PHASE2_PLAN.md section 9.

  python scripts/vol_report.py [--ablation runs/volrisk/ablation] [--importance]

Decision years are 2018-2021: fold 2017 trains on 2015 rows whose 512-day contexts are not yet full.
For every arm: pooled QLIKE of the seed-averaged per-row loss; the change vs the matching no-TSFM setup with
harness's fixed-block bootstrap of daily loss differences (non-overlapping blocks; length from arch's
optimal_block_length, plus 20 and 60 day sensitivity) and a DM test with matching lags; years improved; change without
2020; change vs har_cal; seed spread; spike PR-AUC and matched-rate precision/recall. Solos get Holm-corrected
one-sided DM p-values (one family per learner arm) and paired tests against their controls. A per-year table shows
how much of every gap comes from 2020. The Model Confidence Set runs only on a small pre-declared core set of arms.
Writes report.md and report.json next to the grid.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from arch.bootstrap import MCS, optimal_block_length
from sklearn.metrics import average_precision_score

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "scripts"))
import ablate_vol
from volrisk import candidate, harness

REFS = ["har_cal", "garch", "har_pooled"]
DECISION_YEARS = [2018, 2019, 2020, 2021]
ALPHA = 0.05


def seed_loss(df, seeds):
    """Per-row QLIKE averaged over seeds, and the pooled QLIKE of each seed."""
    per = np.column_stack([harness.qlike_rows(df["rv_fwd"], df[f"s{s}"]) for s in seeds])
    return per.mean(axis=1), per.mean(axis=0)


def block_len(delta):
    """Block length for the bootstrap of daily loss differences, from arch's optimal_block_length, at least 2H."""
    b = float(optimal_block_length(np.asarray(delta))["circular"].iloc[0])
    return int(max(2 * harness.H, math.ceil(b))) if np.isfinite(b) else 2 * harness.H


def contrast(dates, loss, loss_ref, block=None, lags=None):
    """Change of `loss` vs `loss_ref` in percent of the reference, with harness's daily block bootstrap and DM test."""
    delta = (harness.daily_mean(dates, loss) - harness.daily_mean(dates, loss_ref)).sort_index().to_numpy()
    ref = float(np.mean(loss_ref))
    b = block or 2 * harness.H
    lo, hi = harness.block_bootstrap(delta, block=b)
    t, p = harness.dm_test(delta, lags=lags or max(10, harness.H))
    return {"rel_pct": 100 * (float(np.mean(loss)) - ref) / ref, "lo_pct": 100 * lo / ref, "hi_pct": 100 * hi / ref, "dm_t": t, "dm_p": p, "block": b}


def holm(pvals):
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def one_sided(t, p):
    """One-sided p for 'better than the reference' (negative DM t) from a two-sided DM p."""
    return p / 2 if t < 0 else 1 - p / 2


def spike_view(df, fc, thr):
    """Spike = realized variance above the stock's training-period 90th percentile (train rows only).

    PR-AUC uses the forecast relative to that threshold. Precision and recall use a matched alert rate:
    each stock's top 10% of forecasts in the year, so every model raises the same number of alerts.
    """
    tick = df.index.get_level_values("ticker")
    t = tick.map(thr).to_numpy(float)
    label = df["rv_fwd"].to_numpy() > t
    s = pd.Series(fc, index=df.index)
    pred = (s.groupby(level="ticker").rank(pct=True) > 0.9).to_numpy()
    tp = float((pred & label).sum())
    prec = tp / max(pred.sum(), 1)
    rec = tp / max(label.sum(), 1)
    return {"pr_auc": float(average_precision_score(label, fc / t)) if label.any() else float("nan"),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12), "spike_rate": float(label.mean())}


def thresholds(panel, folds):
    return {year: panel[tr].groupby(level="ticker")["rv_fwd"].quantile(0.9).to_dict() for year, tr, _ in folds}


def calibrated_zero_shot(raw, rv, dates, folds):
    """Scale a raw forecast by one constant per fold, fit on that fold's training rows only (the fit part of inner_split)."""
    days = dates.unique().sort_values()
    out = np.full(len(raw), np.nan)
    for _, tr, va in folds:
        idx = np.flatnonzero(tr)
        fit, _ = harness.inner_split(dates[tr], days)
        out[va] = harness.calibrate(rv[idx[fit]], raw[idx[fit]]) * raw[va]
    return out


def zero_shot(panel, folds, name):
    """A model's calibrated median forecast alone (Payu's fit_tsfm), on the same validation rows."""
    path = root / "runs" / "volrisk" / "tsfm" / f"{ablate_vol.CACHE.format(name)}.parquet"
    if not path.exists():
        return None
    raw = candidate.tsfm_raw(pd.read_parquet(path).reindex(panel.index), "median")
    return pd.Series(calibrated_zero_shot(raw, panel["rv_fwd"].to_numpy(), panel.index.get_level_values("date"), folds), index=panel.index)


def per_year(losses, year, names, years, ex2020):
    """Mean QLIKE of each named arm in every fold year, and over the decision years without 2020."""
    t = pd.DataFrame({str(y): {n: float(losses[n][year == y].mean()) for n in names} for y in years})
    t["2018-21 ex 2020"] = [float(losses[n][ex2020].mean()) for n in names]
    return t


def importance(panel, folds, members, cfg):
    """For the all-models setup (seed 0, per fold): gain share per model, and the QLIKE increase on the validation
    year when that model's three columns are permuted together (a bigger increase means the model matters more)."""
    import lightgbm as lgb
    wide = harness.load_wide(root / "data" / "prices" / "raw.parquet")
    ext = harness.load_external(root / "data" / "prices" / "external", wide["close"].index)
    base = candidate.features(wide, ext, panel, root / "data" / "events" / "events.parquet")[candidate.columns(cfg)]
    X = base.join([ablate_vol.tsfm_block(m, panel.index) for m in members])
    A = X.to_numpy(float)
    y, rv = panel["y"].to_numpy(), panel["rv_fwd"].to_numpy()
    dates = panel.index.get_level_values("date")
    group = np.array([next((m for m in members if c.startswith(m + "_")), "base") for c in X.columns])
    gains, perm = [], []
    rng = np.random.default_rng(0)
    for year, tr, va in folds:
        idx = np.flatnonzero(tr)
        fit, tail = harness.inner_split(dates[tr], dates.unique().sort_values())
        dfit = lgb.Dataset(A[idx[fit]], y[idx[fit]])
        dtail = lgb.Dataset(A[idx[tail]], y[idx[tail]], reference=dfit)
        bst = lgb.train(cfg["params"] | {"seed": 0}, dfit, num_boost_round=cfg["rounds"], valid_sets=[dtail], callbacks=[lgb.early_stopping(cfg["early_stop"], verbose=False)])
        c = harness.calibrate(rv[idx[fit]], np.exp(bst.predict(A[idx[fit]], num_iteration=bst.best_iteration)))
        f = lambda M: c * np.exp(bst.predict(M, num_iteration=bst.best_iteration))
        Av = A[va]
        q0 = harness.qlike(rv[va], f(Av))
        row = {}
        for g in ["base"] + list(members):
            M = Av.copy()
            cols = np.flatnonzero(group == g)
            M[:, cols] = M[rng.permutation(len(M))][:, cols]
            row[g] = 100 * (harness.qlike(rv[va], f(M)) - q0) / q0
        perm.append(row)
        gains.append(pd.Series(bst.feature_importance("gain"), index=group).groupby(level=0).sum())
    g = pd.concat(gains, axis=1).mean(axis=1)
    return {"gain_share": (g / g.sum()).sort_values(ascending=False).to_dict(), "perm_qlike_increase_pct": pd.DataFrame(perm).mean().sort_values(ascending=False).to_dict()}


def reference_for(name):
    return "hc_none" if name.startswith("hc_") else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default=str(root / "runs" / "volrisk" / "ablation"))
    ap.add_argument("--importance", action="store_true")
    args = ap.parse_args()
    ab = Path(args.ablation)
    spec = json.loads((ab / "setups.json").read_text())
    seeds, years = spec["seeds"], spec["folds"]
    plan = spec["setups"]

    wide = harness.load_wide(root / "data" / "prices" / "raw.parquet")
    panel = harness.dev_panel(harness.build_panel(wide))
    folds = [f for f in harness.folds(panel) if f[0] in years]
    thr = thresholds(panel, folds)

    grid = {n: pd.read_parquet(ab / f"{n}.parquet") for n in plan if (ab / f"{n}.parquet").exists()}
    if "none" not in grid:
        raise SystemExit("the none setup is missing")
    idx = grid["none"].index
    dates = idx.get_level_values("date").to_numpy()
    rv = grid["none"]["rv_fwd"].to_numpy()
    year = idx.get_level_values("date").year.to_numpy()
    dec = np.isin(year, DECISION_YEARS)
    dyears = [y for y in DECISION_YEARS if y in years]

    losses, fcs, seedq = {}, {}, {}
    for n, df in grid.items():
        assert df.index.equals(idx), n
        losses[n], seedq[n] = seed_loss(df, seeds)
        fcs[n] = df[[f"s{s}" for s in seeds]].mean(axis=1).to_numpy()
    bl = pd.concat([pd.read_parquet(root / "runs" / "volrisk" / f"baselines{harness.HSUF}" / f"forecasts_{y}.parquet") for y in years]).loc[idx]
    for r in REFS:
        losses[r], fcs[r] = harness.qlike_rows(rv, bl[r].to_numpy()), bl[r].to_numpy()
    for m in sorted({m for v in plan.values() for m in v}):
        z = zero_shot(panel, folds, m)
        if z is not None:
            losses[f"zs_{m}"], fcs[f"zs_{m}"] = harness.qlike_rows(rv, z.loc[idx].to_numpy()), z.loc[idx].to_numpy()

    # one block length for every contrast, from the none-vs-har_cal daily difference on the decision years
    d0 = (harness.daily_mean(dates[dec], losses["none"][dec]) - harness.daily_mean(dates[dec], losses["har_cal"][dec])).sort_index().to_numpy()
    B = block_len(d0)

    rows = []
    for n, L in losses.items():
        ref = losses[reference_for(n)] if reference_for(n) in losses else losses["none"]
        r = {"setup": n, "n_models": 1 if n.startswith("zs_") else len(plan.get(n, [])), "qlike": float(L.mean()), "qlike_decision": float(L[dec].mean())}
        if n in seedq:
            r |= {"seed_min": float(seedq[n].min()), "seed_max": float(seedq[n].max()), "seed_sd": float(seedq[n].std(ddof=1)) if len(seeds) > 1 else 0.0}
        c = contrast(dates[dec], L[dec], ref[dec], block=B, lags=B)
        r |= {f"vs_ref_{k}": v for k, v in c.items()}
        r["vs_ref_hi20_pct"] = contrast(dates[dec], L[dec], ref[dec], block=20)["hi_pct"]
        r["vs_ref_hi60_pct"] = contrast(dates[dec], L[dec], ref[dec], block=60)["hi_pct"]
        r["years_better"] = int(sum(L[year == y].mean() < ref[year == y].mean() for y in dyears))
        r["vs_ref_2017_pct"] = 100 * (L[year == 2017].mean() - ref[year == 2017].mean()) / ref[year == 2017].mean() if 2017 in years else float("nan")
        ex = dec & (year != 2020)
        r["vs_ref_ex2020_pct"] = 100 * (L[ex].mean() - ref[ex].mean()) / ref[ex].mean()
        r["vs_har_cal_pct"] = 100 * (L[dec].mean() - losses["har_cal"][dec].mean()) / losses["har_cal"][dec].mean()
        r["vs_har_cal_ex2020_pct"] = 100 * (L[ex].mean() - losses["har_cal"][ex].mean()) / losses["har_cal"][ex].mean()
        sp = pd.DataFrame([spike_view(bl.loc[idx[year == y]].assign(rv_fwd=rv[year == y]), fcs[n][year == y], thr[y]) for y in dyears])
        r |= {f"spike_{k}": float(sp[k].mean()) for k in sp.columns}
        rows.append(r)
    res = pd.DataFrame(rows).set_index("setup")

    # solos: Holm-corrected one-sided DM, at least 3 of 4 decision years, and paired wins over their controls
    res["helps"] = False
    for arm in ["", "hc_"]:
        solos = [n for n, v in plan.items() if len(v) == 1 and not n.startswith("ctl_") and n.startswith(arm) and (arm or not n.startswith("hc_")) and n in res.index]
        if not solos:
            continue
        p1 = [one_sided(res.loc[n, "vs_ref_dm_t"], res.loc[n, "vs_ref_dm_p"]) for n in solos]
        for n, pa in zip(solos, holm(p1)):
            m = plan[n][0]
            ctl = [c for c in [f"ctl_shuffled_{m}", "ctl_random_chronos2", "ctl_harclassic"] if c in losses]
            beats = {c: contrast(dates[dec], losses[n][dec], losses[c][dec], block=B, lags=B)["hi_pct"] < 0 for c in ctl}
            hc = contrast(dates[dec], losses[n][dec], losses["ctl_harclassic"][dec], block=B, lags=B) if "ctl_harclassic" in losses else {}
            res.loc[n, "p_holm"] = float(pa)
            res.loc[n, "beats_controls"] = bool(all(beats.values())) if beats else False
            res.loc[n, "vs_harclassic_pct"] = hc.get("rel_pct", float("nan"))
            res.loc[n, "vs_harclassic_hi_pct"] = hc.get("hi_pct", float("nan"))
            res.loc[n, "helps"] = bool(pa < ALPHA and res.loc[n, "years_better"] >= 3 and res.loc[n, "beats_controls"])

    # combos are descriptive: change vs their best member's solo
    for n, v in plan.items():
        if len(v) > 1 and n in res.index:
            pre = "hc_" if n.startswith("hc_") else ""
            best_member = min((res.loc[pre + m, "qlike_decision"] for m in v if pre + m in res.index), default=np.nan)
            res.loc[n, "vs_best_member_pct"] = 100 * (res.loc[n, "qlike_decision"] - best_member) / best_member

    aa = res.loc["ctl_aa_none"].to_dict() if "ctl_aa_none" in res.index else {}
    if aa:
        aa["p_one_sided_unadjusted"] = one_sided(aa["vs_ref_dm_t"], aa["vs_ref_dm_p"])
    # the years rule is only informative if the null controls fail it
    weak_years_rule = [n for n in res.index if n.startswith("ctl_") and res.loc[n, "years_better"] >= 3 and res.loc[n, "vs_ref_rel_pct"] < 0]

    # MCS on a small pre-declared core set only: with ~100 near-duplicate arms and one crash year it keeps almost everything
    plain_solos = [n for n, v in plan.items() if len(v) == 1 and not n.startswith(("ctl_", "hc_")) and n in losses]
    core = [n for n in REFS + ["none", "hc_none", "all", "hc_all", "ctl_harclassic"] + plain_solos if n in losses]
    ex = dec & (year != 2020)
    res["in_mcs_core"] = np.nan
    res["in_mcs_core_ex2020"] = np.nan
    mcs_kept = {}
    for col, mask in [("in_mcs_core", dec), ("in_mcs_core_ex2020", ex)]:
        daily = pd.DataFrame({n: harness.daily_mean(dates[mask], losses[n][mask]) for n in core}).sort_index()
        mcs = MCS(daily, size=0.10, block_size=B, method="R", reps=1000, seed=0)
        mcs.compute()
        res[col] = res[col].astype(object)
        for n in core:
            res.loc[n, col] = n in mcs.included
        mcs_kept[col] = sorted(mcs.included)

    arms = [n for n in grid if not n.startswith("ctl_")]
    best_grid = res.loc[arms, "qlike_decision"].idxmin()
    band = res.loc[best_grid, "qlike_decision"] + res.loc[best_grid, "seed_sd"]
    close = res.loc[arms][res.loc[arms, "qlike_decision"] <= band]
    finalist = close.sort_values(["n_models", "qlike_decision"]).index[0]
    best_overall = res.loc[[n for n in res.index if not n.startswith("ctl_")], "qlike_decision"].idxmin()
    incumbent_stays = bool(res.loc[best_grid, "qlike_decision"] >= res.loc["har_cal", "qlike_decision"])

    names = [n for n in REFS + ["none", "hc_none", "ctl_aa_none", "ctl_harclassic"] + plain_solos + ["all", "hc_all", best_grid] if n in losses]
    names += [min((n for n in losses if n.startswith("zs_") and n != "zs_chronos2rand"), key=lambda n: res.loc[n, "qlike_decision"], default=None)]
    names = list(dict.fromkeys(n for n in names if n))
    py = per_year(losses, year, names, years, ex)

    out = {"decision_years": dyears, "block": B, "best_overall": best_overall, "best_grid_arm": best_grid, "incumbent_stays": incumbent_stays,
           "finalist": finalist, "within_one_sd_of_best_grid_arm": close.index.tolist(), "mcs_core": core, "mcs_kept": mcs_kept,
           "aa_null": aa, "controls_passing_years_rule": weak_years_rule, "per_year_qlike": py.to_dict(orient="index"),
           "rows": res.reset_index().to_dict(orient="records")}
    if args.importance and "all" in plan:
        out["importance_all_models"] = importance(panel, folds, plan["all"], candidate.CONFIG)
    (ab / "report.json").write_text(json.dumps(out, indent=2, default=float) + "\n")

    show = ["n_models", "qlike_decision", "vs_ref_rel_pct", "vs_ref_lo_pct", "vs_ref_hi_pct", "vs_ref_hi60_pct", "years_better", "vs_ref_2017_pct", "vs_ref_ex2020_pct", "vs_har_cal_pct",
            "vs_har_cal_ex2020_pct", "seed_sd", "p_holm", "beats_controls", "vs_harclassic_pct", "vs_harclassic_hi_pct", "vs_best_member_pct", "spike_pr_auc", "spike_f1",
            "in_mcs_core", "in_mcs_core_ex2020", "helps"]
    show = [c for c in show if c in res.columns]
    fmt = lambda v: "" if isinstance(v, float) and np.isnan(v) else (f"{v:.4f}" if isinstance(v, float) and abs(v) < 1 else (f"{v:.2f}" if isinstance(v, float) else str(v)))
    tab = res[show].sort_values("qlike_decision")
    q = lambda n: res.loc[n, "qlike_decision"]
    solo_ex = res.loc[plain_solos, "vs_ref_ex2020_pct"] if plain_solos else pd.Series(dtype=float)
    md = ["# Phase 2 ablation report", "",
          f"Decision years {dyears} (2017 shown separately). Seed-averaged QLIKE, lower is better. Changes are vs the matching no-TSFM setup (`none`, or `hc_none` for the har_cal-boosted arm), "
          f"with a 95% fixed-block bootstrap of daily loss differences (non-overlapping {B}-day blocks; upper bound at 60 days also shown).", "",
          "## Headline", "",
          f"- Best overall (grid, baselines and zero-shot): `{best_overall}` at {q(best_overall):.4f}.",
          f"- Best grid arm: `{best_grid}` at {q(best_grid):.4f} ({res.loc[best_grid, 'vs_har_cal_pct']:+.2f}% vs `har_cal`). "
          + ("**No grid arm beats `har_cal`, so the incumbent stays.**" if incumbent_stays else "It beats `har_cal`."),
          f"- Finalist among grid arms (fewest TSFMs within one seed-SD of the best grid arm): `{finalist}`.",
          f"- 2020 drives the pooled numbers. Outside 2020, `none` is {res.loc['none', 'vs_har_cal_ex2020_pct']:+.2f}% vs `har_cal`, and the TSFM solos change by "
          f"{solo_ex.min():+.2f}% to {solo_ex.max():+.2f}% vs `none`." if len(solo_ex) else "",
          f"- Solos that help under the full rule (Holm p < {ALPHA}, at least 3 of 4 years, beat their shuffled, random-weight and harclassic controls): "
          + (", ".join(f"`{n}`" for n in res.index[res['helps'].astype(bool)]) or "none") + ".",
          f"- A/A null (`none` refit with other seeds): {aa.get('vs_ref_rel_pct', float('nan')):+.2f}%, upper bound {aa.get('vs_ref_hi_pct', float('nan')):+.2f}%, "
          f"years better {aa.get('years_better', '')}, one-sided p {aa.get('p_one_sided_unadjusted', float('nan')):.2f}."
          + (f" The years rule alone is weak: these controls also improve at least 3 of 4 years: {', '.join(f'`{n}`' for n in weak_years_rule)}." if weak_years_rule else ""),
          f"- Model Confidence Set (10%) on {len(core)} pre-declared core arms keeps {len(mcs_kept['in_mcs_core'])} on 2018-2021 and "
          f"{len(mcs_kept['in_mcs_core_ex2020'])} outside 2020: {', '.join(f'`{n}`' for n in mcs_kept['in_mcs_core_ex2020'])}.", "",
          "## QLIKE by year", "",
          "| setup | " + " | ".join(py.columns) + " |", "|---|" + "---|" * len(py.columns)]
    md += ["| " + n + " | " + " | ".join(f"{v:.4f}" for v in r) + " |" for n, r in py.iterrows()]
    md += ["", "## All arms", "", "| setup | " + " | ".join(show) + " |", "|---|" + "---|" * len(show)]
    md += ["| " + n + " | " + " | ".join(fmt(v) for v in r) + " |" for n, r in tab.iterrows()]
    if "importance_all_models" in out:
        imp = out["importance_all_models"]
        md += ["", "## Column groups in the all-models setup (seed 0, mean over folds)", "", "| group | gain share | QLIKE increase when permuted (%) |", "|---|---|---|"]
        md += [f"| {g} | {imp['gain_share'].get(g, 0):.1%} | {imp['perm_qlike_increase_pct'].get(g, 0):.2f} |" for g in imp["gain_share"]]
    (ab / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:14]))


if __name__ == "__main__":
    main()
