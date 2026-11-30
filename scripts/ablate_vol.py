"""Phase 2 ablation: which frozen TSFMs' forecast features help Payu's LightGBM volatility forecaster?

Every setup uses the same learner (candidate.CONFIG: LightGBM, L2 loss, the 39 base features), the same folds
(2017-2021, development only) and the same seeds, and differs only in which models' columns are added:
{model}_med, {model}_mean, {model}_spread from candidate.tsfm_features on that model's zoo_ cache.

  python scripts/ablate_vol.py                      # full grid, resumes setups already written
  python scripts/ablate_vol.py --models chronos_bolt moirai2 --folds 2017 2018 --seeds 0 --out runs/volrisk/ablation_smoke

Writes runs/volrisk/ablation/<setup>.parquet with the forecast per seed for every validation row, plus setups.json.
Scoring lives in scripts/vol_report.py, so the grid never looks at its own results while it runs.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import candidate, harness

MODELS = ["chronos2", "chronos_bolt", "timesfm", "moirai2", "tirex", "timestral", "exaone"]
CACHE = "zoo_{}_lpk1_c512"
COLS = ["med", "mean", "spread"]


def setups(models, max_k=3):
    """none, every combo of 1..max_k models, all models; then the controls. Names are stable and sorted."""
    out = {"none": []}
    for k in range(1, min(max_k, len(models)) + 1):
        for c in itertools.combinations(sorted(models), k):
            out["+".join(c)] = list(c)
    if len(models) > max_k:
        out["all"] = sorted(models)
    return out


NOISE = [3, 6, 21]
AA_SEED_OFFSET = 3
CONTROL_SEED = 12345


def controls(models):
    """Controls, each answering one way a gain could be fake. Shuffle and noise use one fixed seed, independent of fold."""
    out = {"ctl_random_chronos2": ["chronos2rand"], "ctl_harclassic": ["harclassic"]}
    out |= {f"ctl_shuffled_{m}": [m] for m in sorted(models)}
    out |= {f"ctl_noise{k}": [] for k in NOISE}
    # A/A null: the no-TSFM setup again with other seeds, run through the same decision rule
    out["ctl_aa_none"] = []
    return out


def boosted_arm(models):
    """Second learner: gamma-loss LightGBM boosted on har_cal's forecast, for none, the solos and all models."""
    out = {"hc_none": []}
    out |= {f"hc_{m}": [m] for m in sorted(models)}
    out["hc_all"] = sorted(models)
    return out


def config_for(name):
    return candidate.merge(candidate.CONFIG, {"loss": "gamma", "base": "har_cal"}) if name.startswith("hc_") else candidate.CONFIG


def tsfm_block(name, index):
    path = root / "runs" / "volrisk" / "tsfm" / f"{CACHE.format(name)}.parquet"
    S = pd.read_parquet(path).reindex(index)
    miss = int(S.isna().all(axis=1).sum())
    if miss:
        raise ValueError(f"{miss} panel rows missing from {path.name}")
    return candidate.tsfm_features(S, f"{name}_")


def shuffle_within_date(block, seed):
    """Permute the rows of each date across stocks: every date keeps its set of values, but which stock gets which is random."""
    rng = np.random.default_rng(seed)
    dates = block.index.get_level_values("date")
    out = block.to_numpy().copy()
    for d in np.unique(dates):
        i = np.flatnonzero(dates == d)
        out[i] = out[rng.permutation(i)]
    return pd.DataFrame(out, index=block.index, columns=[f"shuf_{c}" for c in block.columns])


def noise_block(index, k, seed):
    return pd.DataFrame(np.random.default_rng(seed).standard_normal((len(index), k)), index=index, columns=[f"noise{j}" for j in range(k)])


def design_matrix(base, blocks, setup, members, seed_for_controls=CONTROL_SEED):
    if setup.startswith("ctl_shuffled_"):
        return base.join(shuffle_within_date(blocks[members[0]], seed_for_controls))
    if setup.startswith("ctl_noise"):
        return base.join(noise_block(base.index, int(setup[len("ctl_noise"):]), seed_for_controls))
    return base.join([blocks[m] for m in members]) if members else base


def load_bases(year, panel, tr, va):
    d = root / "runs" / "volrisk" / f"bases{harness.HSUF}"
    return pd.read_parquet(d / f"train_{year}.parquet").loc[panel.index[tr]], pd.read_parquet(d / f"val_{year}.parquet").loc[panel.index[va]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--max-k", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--no-boosted", action="store_true", help="skip the gamma-on-har_cal learner arm")
    ap.add_argument("--out", default=str(root / "runs" / "volrisk" / "ablation"))
    args = ap.parse_args()

    wide = harness.load_wide(root / "data" / "prices" / "raw.parquet")
    panel = harness.dev_panel(harness.build_panel(wide))
    ext = harness.load_external(root / "data" / "prices" / "external", wide["close"].index)
    cfg = candidate.CONFIG
    base = candidate.features(wide, ext, panel, root / "data" / "events" / "events.parquet")[candidate.columns(cfg)]
    y, rv = panel["y"].to_numpy(), panel["rv_fwd"].to_numpy()
    dates = panel.index.get_level_values("date")
    folds = [f for f in harness.folds(panel) if f[0] in args.folds]
    # no target may end in the locked period
    assert (panel["tend"] < pd.Timestamp(harness.DEV_END)).all()

    plan = setups(args.models, args.max_k) | ({} if args.no_controls else controls(args.models)) | ({} if args.no_boosted else boosted_arm(args.models))
    need = sorted({m for v in plan.values() for m in v})
    blocks = {m: tsfm_block(m, panel.index) for m in need}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "setups.json").write_text(json.dumps({"setups": plan, "seeds": args.seeds, "folds": args.folds, "config": cfg, "boosted_config": config_for("hc_none"),
                                                  "aa_seeds": [s + AA_SEED_OFFSET for s in args.seeds], "control_seed": CONTROL_SEED, "base_columns": list(base.columns)}, indent=2, default=str) + "\n")
    print(f"{len(plan)} setups x {len(folds)} folds x {len(args.seeds)} seeds = {len(plan) * len(folds) * len(args.seeds)} fits", flush=True)

    t0 = time.time()
    for n, (name, members) in enumerate(plan.items()):
        path = out / f"{name}.parquet"
        if path.exists():
            continue
        X = design_matrix(base, blocks, name, members)
        c = config_for(name)
        frames = []
        for year, tr, va in folds:
            fc = {"rv_fwd": rv[va], "fold": year}
            kw = dict(zip(["base_tr", "base_va"], load_bases(year, panel, tr, va))) if c["base"] else {}
            for s in args.seeds:
                # columns are always s0, s1, s2; the A/A control fits them with seeds shifted by AA_SEED_OFFSET
                fit_seed = s + AA_SEED_OFFSET if name == "ctl_aa_none" else s
                f, info = candidate.fit_predict(X[tr], y[tr], rv[tr], dates[tr], X[va], c, fit_seed, **kw)
                fc[f"s{s}"] = f
                fc[f"iter_s{s}"] = info["best_iter"]
            frames.append(pd.DataFrame(fc, index=panel.index[va]))
        df = pd.concat(frames)
        df.attrs["n_features"] = X.shape[1]
        df.to_parquet(path)
        print(f"[{n + 1}/{len(plan)}] {name}: {X.shape[1]} features, {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
