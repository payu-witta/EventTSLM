import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import candidate, harness


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_runner():
    spec = importlib.util.spec_from_file_location("run_vol", root / "scripts" / "run_vol.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def truncate(wide, idx):
    out = {}
    for k, w in wide.items():
        w = w.reindex(idx)
        if w.isna().any().any():
            raise ValueError(f"missing cells in {k}")
        out[k] = w
    return out


def split(panel):
    return panel.index.isin(harness.dev_panel(panel).index), panel.index.isin(harness.confirmation_panel(panel).index)


def cross_lgb(pa, tra, pb, vb):
    p = pd.concat([pa, pb])
    train = np.r_[tra, np.zeros(len(pb), bool)]
    val = np.r_[np.zeros(len(pa), bool), vb]
    return harness.bl_lgb_har(p, train, val)


def hold_base(wide_h, ph, tr, va, p50, tr50):
    parts = [harness.bl_rv5(ph, va), harness.bl_rv22(ph, va), harness.bl_ewma(ph, va), harness.bl_har_ticker(ph, tr, va), harness.bl_har_pooled(ph, tr, va), harness.bl_garch(wide_h, ph, tr, va), cross_lgb(p50, tr50, ph, va)]
    return pd.DataFrame(dict(zip(harness.COLS, parts)), index=ph.index[va])


def fit_cand(Xa, pa, ma, Xb, btr, bva, cfg):
    dates = pa.index.get_level_values("date")[ma]
    return candidate.fit_predict(Xa[ma], pa["y"].to_numpy()[ma], pa["rv_fwd"].to_numpy()[ma], dates, Xb, cfg, 0, base_va=bva, base_tr=btr)[0]


def frame(panel, mask, base, f):
    df = base.copy()
    df.insert(0, "cand", f)
    df.insert(0, "rv_fwd", panel["rv_fwd"].to_numpy()[mask])
    return df


def score(cfg):
    d = root / "data"
    wide = harness.load_wide(d / "prices" / "raw.parquet")
    idx = wide["close"].index
    ext = harness.load_external(d / "prices" / "external", idx)
    wide_h = truncate(harness.load_holdout(d / "prices" / "holdout" / "raw.parquet"), idx)
    panel = harness.build_panel(wide)
    panel_h = harness.build_panel(wide_h)
    dv, cf = split(panel)
    dvh, cfh = split(panel_h)
    cols = candidate.columns(cfg)
    X = candidate.features(wide, ext, panel, d / "events" / "events.parquet")[cols]
    Xh = candidate.features(wide_h, ext, panel_h, d / "events" / "holdout_events.parquet", market_wide=wide)[cols]
    axes = {}
    b1 = harness.run_baselines(wide, panel, dv, cf)
    btr, bva = harness.bases(wide, panel, dv, cf)
    axes["dev50"] = {"2022": frame(panel, cf, b1, fit_cand(X, panel, dv, X[cf], btr, bva, cfg))}
    b2 = hold_base(wide_h, panel_h, dvh, cfh, panel, dv)
    bva_h = harness.bases(wide_h, panel_h, dvh, cfh)[1]
    axes["holdout"] = {"2022": frame(panel_h, cfh, b2, fit_cand(X, panel, dv, Xh[cfh], btr, bva_h, cfg))}
    dp = harness.dev_panel(panel)
    dh = harness.dev_panel(panel_h)
    Xd = X[dv]
    Xdh = Xh[dvh]
    axes["holdout_folds"] = {}
    for (y, tr, va), (_, trh, vah) in zip(harness.folds(dp), harness.folds(dh)):
        b3 = hold_base(wide_h, dh, trh, vah, dp, tr)
        btr3 = harness.bases(wide, dp, tr, va)[0]
        bva3 = harness.bases(wide_h, dh, trh, vah)[1]
        axes["holdout_folds"][str(y)] = frame(dh, vah, b3, fit_cand(Xd, dp, tr, Xdh[vah], btr3, bva3, cfg))
    return axes


def write_all(conf, hashes, cfg, axes):
    rv = load_runner()
    specs = [("cand", "garch"), ("cand", "har_pooled")] + [(c, None if c == "har_pooled" else "har_pooled") for c in harness.COLS]
    forecasts = {}
    for name, frames in axes.items():
        for k, df in frames.items():
            fn = f"forecasts_{name}_{k}.parquet"
            df.to_parquet(conf / fn)
            forecasts[fn] = sha(conf / fn)
    res = {"trial": hashes["trial"], "head": hashes["head"], "config_hash": rv.config_hash(cfg), "frozen_files": hashes["files"], "forecasts_sha256": forecasts, "tickers": {}, "axes": {}}
    md = [f"# Confirmation read of {hashes['trial']}\n"]
    for name, frames in axes.items():
        n = next(iter(frames.values())).index.get_level_values("ticker").nunique()
        res["tickers"][name] = n
        res["axes"][name] = {}
        md.append(f"## {name} ({n} tickers)\n")
        for col, ref in specs:
            rows = rv.eval_rows(frames, col, ref)
            label = col if ref is None else f"{col} vs {ref}"
            res["axes"][name][label] = rows
            md.append(f"### {label}\n")
            md.append(rv.table_md(rows, ref or "har_pooled").replace(rv.FOOTER, rv.FOOTER.replace("50", str(n))))
    res["garch_nonconverged"] = [list(x) for x in harness.garch_bad]
    text = "\n".join(md)
    (conf / "tables.md").write_text(text, encoding="utf-8")
    (conf / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(text)


def main():
    conf = root / "runs" / "volrisk" / "confirmation"
    frozen = root / "runs" / "volrisk" / "frozen"
    if not (root / "DONOTCOMMIT" / "confirmation_authorized.txt").exists():
        sys.exit("not authorized")
    if (conf / "lock").exists() or (conf / "results.json").exists():
        sys.exit("confirmation already read")
    if not (frozen / "hashes.json").is_file():
        sys.exit("no frozen hashes")
    hashes = json.loads((frozen / "hashes.json").read_text())
    bad = [k for k, v in hashes["files"].items() if not (root / k).is_file() or sha(root / k) != v]
    if bad:
        sys.exit("hash mismatch: " + ", ".join(bad))
    conf.mkdir(parents=True, exist_ok=True)
    try:
        with open(conf / "lock", "x") as f:
            f.write(datetime.now(timezone.utc).isoformat() + "\n")
    except FileExistsError:
        sys.exit("confirmation already read")
    os.environ["VOLRISK_CONFIRMATION"] = "1"
    cfg = json.loads((frozen / "config.json").read_text())
    write_all(conf, hashes, cfg, score(cfg))


if __name__ == "__main__":
    main()
