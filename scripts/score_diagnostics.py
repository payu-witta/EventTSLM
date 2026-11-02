import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_confirmation as sc
from volrisk import candidate, harness

NAMES = ["u030", "u009"]
BUCKETS = [(0, 5), (6, 21), (22, 42), (43, 63)]
REGRESSORS = ["lrv1", "lrv5", "lrv22", "lvix", "er5_est"]
PAIRS = [("u030", "har_cal"), ("u009", "har_cal"), ("har_cal", "garch"), ("har_cal", "har_pooled"), ("u030_noer", "u030"), ("u009_noer", "u009"), ("u030_noer", "har_cal"), ("u030_noer", "garch"), ("u009_noer", "garch")]
MODELS = ["u030", "u009", "u030_noer", "u009_noer", "har_cal", "garch", "har_pooled"]
FOOTER = "Registered diagnostic on the spent 2022 axes under D17, no selection step, not a pass or fail test, cannot change the confirmed claim. Rows overlap in time and share market dates."
HYPOTHESIS = "amendment 3 earnings-aware benchmark and earnings-feature ablation on the 2022 axes"


def cal_design(panel, X):
    tk = pd.get_dummies(panel.index.get_level_values("ticker")).to_numpy(float)
    s = X["since_er"].to_numpy(float)
    b = np.column_stack([(s >= lo) & (s <= hi) for lo, hi in BUCKETS]).astype(float)
    return np.column_stack([tk, X[REGRESSORS].to_numpy(float), b])


def har_cal(panel, X, train, val):
    x = cal_design(panel, X)
    b = np.linalg.lstsq(x[train], panel["y"].to_numpy()[train], rcond=None)[0]
    c = harness.calibrate(panel["rv_fwd"].to_numpy()[train], np.exp(x[train] @ b))
    return c * np.exp(x[val] @ b)


def axis_frame(name, j, cfgs, saved):
    idx = j["pv"].index[j["mv"]]
    s = saved.reindex(idx)
    rv = j["pv"]["rv_fwd"].to_numpy()[j["mv"]]
    if s.isna().any().any() or not np.allclose(s["rv_fwd"].to_numpy(), rv):
        raise ValueError(f"saved {name} forecasts do not align")
    noer = {n: candidate.merge(cfgs[n], {"groups.since_er": False, "extras.to_er_est": False}) for n in NAMES}
    cols = {"rv_fwd": rv}
    cols |= {n: s[f"cand_{n}"].to_numpy() for n in NAMES}
    cols |= {f"{n}_noer": sc.fit_cand(j, noer[n]) for n in NAMES}
    cols["har_cal"] = har_cal(j["pv"], j["Xt"], j["mt"], j["mv"])
    cols |= {c: s[c].to_numpy() for c in ("garch", "har_pooled")}
    return pd.DataFrame(cols, index=idx)[["rv_fwd"] + MODELS]


def by_year(df):
    return {str(y): g for y, g in df.groupby(df.index.get_level_values("date").year)}


def write_all(out, rv, head, frames):
    res = {"head": head, "pooled_qlike": {}, "forecasts_sha256": {}, "axes": {}}
    md = ["# Registered diagnostics of amendment 3 on the spent 2022 axes\n"]
    for name, df in frames.items():
        df.to_parquet(out / f"forecasts_{name}.parquet")
        res["forecasts_sha256"][f"forecasts_{name}.parquet"] = sc.sha(out / f"forecasts_{name}.parquet")
        res["pooled_qlike"][name] = {m: harness.qlike(df["rv_fwd"].to_numpy(), df[m].to_numpy()) for m in MODELS}
        res["axes"][name] = {}
        n = df.index.get_level_values("ticker").nunique()
        md.append(f"## {name} ({n} tickers)\n")
        for a, b in PAIRS:
            rows = rv.eval_rows(by_year(df), a, b)
            res["axes"][name][f"{a} vs {b}"] = rows
            md.append(f"### {a} vs {b}\n")
            md.append(rv.table_md(rows, b).replace(rv.FOOTER, FOOTER))
    text = "\n".join(md)
    (out / "tables.md").write_text(text, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res, text


def main():
    root = sc.root
    conf = root / "runs" / "volrisk" / "confirmation"
    out = root / "runs" / "volrisk" / "diagnostics"
    if harness.H != 5:
        sys.exit("diagnostics are registered for the five-session horizon")
    if sc.git("status", "--porcelain"):
        sys.exit("dirty tree")
    if not (conf / "results.json").is_file():
        sys.exit("no confirmation results")
    if out.exists():
        sys.exit("diagnostics already run")
    shas = json.loads((conf / "results.json").read_text())["forecasts_sha256"]
    files = [f"forecasts_{a}_2022.parquet" for a in ("dev50", "holdout")]
    if any(not (conf / f).is_file() or sc.sha(conf / f) != shas.get(f) for f in files):
        sys.exit("saved confirmation forecasts do not match results.json")
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        sys.exit("diagnostics already run")
    head = sc.git("rev-parse", "HEAD")
    (out / "started").write_text(datetime.now(timezone.utc).isoformat() + "\n" + f"head={head}\n")
    os.environ["VOLRISK_CONFIRMATION"] = "1"
    t0 = time.time()
    cfgs = {n: json.loads((root / "runs" / "volrisk" / "frozen" / f"config_{n}.json").read_text()) for n in NAMES}
    jobs, _ = sc.prepare(folds=False)
    frames = {j["axis"]: axis_frame(j["axis"], j, cfgs, pd.read_parquet(conf / f"forecasts_{j['axis']}_2022.parquet")) for j in jobs}
    rv = sc.load_runner()
    res, text = write_all(out, rv, head, frames)
    q = ",".join(f"{a}.{m}={v:.6f}" for a, d in res["pooled_qlike"].items() for m, v in d.items())
    digest = sc.sha(out / "results.json")
    row = {"trial": "diag_calendar_2022", "hypothesis": HYPOTHESIS, "code_hash": rv.code_hash(), "config_hash": rv.config_hash(cfgs), "fold_qlike": q, "pooled_qlike": "NA", "interval": "NA", "runtime_s": round(time.time() - t0, 1), "seed": 0, "status": "diagnostic", "note": f"head={head} results_sha256={digest}"}
    rv.append_ledger(root / "DONOTCOMMIT" / "trials.tsv", row)
    print(text)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit("no arguments accepted")
    main()
