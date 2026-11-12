import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import candidate, harness

BASE_COLS = ["garch", "ewma", "har_pooled"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True, env=env).stdout.strip()


def load_runner():
    spec = importlib.util.spec_from_file_location("run_vol", root / "scripts" / "run_vol.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bad_cells(path):
    a = pd.read_parquet(path, columns=["close", "adj_close"]).to_numpy(float)
    return int((~(a > 0) | ~np.isfinite(a)).sum())


def nonfinite(a):
    return int((~np.isfinite(np.asarray(a, dtype=float))).sum())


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


def fit_cand(j, cfg):
    cols = candidate.columns(cfg)
    pa, ma = j["pa"], j["ma"]
    dates = pa.index.get_level_values("date")[ma]
    return candidate.fit_predict(j["Xa"][ma][cols], pa["y"].to_numpy()[ma], pa["rv_fwd"].to_numpy()[ma], dates, j["Xb"][cols], cfg, 0, base_va=j["bva"], base_tr=j["btr"])[0]


def frame(panel, mask, base, cands):
    df = base.copy()
    for i, (n, f) in enumerate(cands.items()):
        df.insert(i, f"cand_{n}", f)
    df.insert(0, "rv_fwd", panel["rv_fwd"].to_numpy()[mask])
    return df


def prepare(folds=True):
    d = root / "data"
    wide = harness.load_wide(d / "prices" / "raw.parquet")
    idx = wide["close"].index
    ext = harness.load_external(d / "prices" / "external", idx)
    wide_h = truncate(harness.load_holdout(d / "prices" / "holdout" / "raw.parquet"), idx)
    panel = harness.build_panel(wide)
    panel_h = harness.build_panel(wide_h)
    dv, cf = split(panel)
    dvh, cfh = split(panel_h)
    Xf = candidate.features(wide, ext, panel, d / "events" / "events.parquet")
    Xhf = candidate.features(wide_h, ext, panel_h, d / "events" / "holdout_events.parquet", market_wide=wide)
    btr, bva = harness.bases(wide, panel, dv, cf)
    bva_h = harness.bases(wide_h, panel_h, dvh, cfh)[1]
    jobs = []
    jobs.append({"axis": "dev50", "key": "2022", "pv": panel, "mv": cf, "bl": partial(harness.run_baselines, wide, panel, dv, cf), "Xa": Xf, "pa": panel, "ma": dv, "Xb": Xf[cf], "btr": btr, "bva": bva, "Xt": Xf, "mt": dv})
    jobs.append({"axis": "holdout", "key": "2022", "pv": panel_h, "mv": cfh, "bl": partial(hold_base, wide_h, panel_h, dvh, cfh, panel, dv), "Xa": Xf, "pa": panel, "ma": dv, "Xb": Xhf[cfh], "btr": btr, "bva": bva_h, "Xt": Xhf, "mt": dvh})
    if not folds:
        return jobs, [Xf, Xhf]
    dp = harness.dev_panel(panel)
    dh = harness.dev_panel(panel_h)
    Xd = Xf[dv]
    Xdh = Xhf[dvh]
    for (y, tr, va), (_, trh, vah) in zip(harness.folds(dp), harness.folds(dh)):
        btr3 = harness.bases(wide, dp, tr, va)[0]
        bva3 = harness.bases(wide_h, dh, trh, vah)[1]
        jobs.append({"axis": "holdout_folds", "key": str(y), "pv": dh, "mv": vah, "bl": partial(hold_base, wide_h, dh, trh, vah, dp, tr), "Xa": Xd, "pa": dp, "ma": tr, "Xb": Xdh[vah], "btr": btr3, "bva": bva3})
    return jobs, [Xf, Xhf]


def count_all(jobs, feats):
    t = sum(nonfinite(j["pv"][c].to_numpy()[j["mv"]]) for j in jobs for c in ("rv_fwd", "y"))
    b = sum(nonfinite(df[c]) for j in jobs for df in (j["btr"], j["bva"]) for c in BASE_COLS)
    return t, b, [nonfinite(x.to_numpy(float)) for x in feats]


def score(jobs, cfgs):
    axes = {}
    for j in jobs:
        base = j["bl"]()
        cands = {n: fit_cand(j, cfg) for n, cfg in cfgs.items()}
        axes.setdefault(j["axis"], {})[j["key"]] = frame(j["pv"], j["mv"], base, cands)
    return axes


def write_all(conf, hashes, cfgs, axes):
    rv = load_runner()
    names = list(cfgs)
    specs = [(f"cand_{n}", r, f"{n} vs {r}") for n in names for r in ("garch", "har_pooled")]
    specs += [(c, None if c == "har_pooled" else "har_pooled", c if c == "har_pooled" else f"{c} vs har_pooled") for c in harness.COLS]
    forecasts = {}
    for name, frames in axes.items():
        for k, df in frames.items():
            fn = f"forecasts_{name}_{k}.parquet"
            df.to_parquet(conf / fn)
            forecasts[fn] = sha(conf / fn)
    res = {"horizon": harness.H, "primary": names[0], "secondaries": names[1:], "head": hashes["head"], "config_hashes": {n: rv.config_hash(c) for n, c in cfgs.items()}, "frozen_files": hashes["files"], "forecasts_sha256": forecasts, "tickers": {}, "axes": {}}
    md = [f"# Confirmation read of {names[0]} with secondaries {', '.join(names[1:])}\n"]
    for name, frames in axes.items():
        n = next(iter(frames.values())).index.get_level_values("ticker").nunique()
        res["tickers"][name] = n
        res["axes"][name] = {}
        md.append(f"## {name} ({n} tickers)\n")
        for col, ref, label in specs:
            rows = rv.eval_rows(frames, col, ref)
            res["axes"][name][label] = rows
            md.append(f"### {label}\n")
            md.append(rv.table_md(rows, ref or "har_pooled").replace(rv.FOOTER, rv.FOOTER.replace("50", str(n))))
    res["garch_nonconverged"] = [list(x) for x in harness.garch_bad]
    text = "\n".join(md)
    (conf / "tables.md").write_text(text, encoding="utf-8")
    (conf / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(text)


def main():
    suf = harness.HSUF
    conf = root / "runs" / "volrisk" / f"confirmation{suf}"
    frozen = root / "runs" / "volrisk" / f"frozen{suf}"
    auth = root / "DONOTCOMMIT" / f"confirmation_authorized{suf}.txt"
    if not auth.is_file():
        sys.exit("not authorized")
    text = auth.read_text().strip()
    if len(text) < 40:
        sys.exit("authorization text too short")
    hp = frozen / "hashes.json"
    if not hp.is_file():
        sys.exit("no frozen hashes")
    hashes = json.loads(hp.read_text())
    if hashes.get("horizon") != harness.H:
        sys.exit("horizon mismatch")
    if git("rev-parse", "HEAD") != hashes["head"]:
        sys.exit("head mismatch")
    if git("status", "--porcelain"):
        sys.exit("dirty tree")
    lines = [s.strip() for s in text.splitlines()]
    if f"head={hashes['head']}" not in lines or f"hashes_sha256={sha(hp)}" not in lines:
        sys.exit("authorization does not pin the freeze")
    if (conf / "lock").exists() or (conf / "results.json").exists():
        sys.exit("confirmation already read")
    bad = [k for k, v in hashes["files"].items() if not (root / k).is_file() or sha(root / k) != v]
    if bad:
        sys.exit("hash mismatch: " + ", ".join(bad))
    a = bad_cells(root / "data" / "prices" / "raw.parquet")
    b = bad_cells(root / "data" / "prices" / "holdout" / "raw.parquet")
    print(f"pre-flight prices: bad cells {a} (50 tickers) {b} (holdout)")
    if a or b:
        sys.exit("pre-flight failed")
    conf.mkdir(parents=True, exist_ok=True)
    try:
        with open(conf / "lock", "x") as f:
            f.write(datetime.now(timezone.utc).isoformat() + "\n")
    except FileExistsError:
        sys.exit("confirmation already read")
    os.environ["VOLRISK_CONFIRMATION"] = "1"
    names = [hashes["trial"]] + hashes["secondaries"]
    cfgs = {n: json.loads((frozen / f"config_{n}.json").read_text()) for n in names}
    jobs, feats = prepare()
    t, nb, nf = count_all(jobs, feats)
    print(f"pre-flight counts: targets {t} bases {nb} features50 {nf[0]} featuresh {nf[1]}")
    if t or nb:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (conf / f"preflight_failed_{stamp}.txt").write_text(f"targets {t}\nbases {nb}\nfeatures50 {nf[0]}\nfeaturesh {nf[1]}\n", encoding="utf-8")
        (conf / "lock").unlink()
        sys.exit("pre-flight failed")
    write_all(conf, hashes, cfgs, score(jobs, cfgs))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit("no arguments accepted")
    if Path(harness.__file__).resolve() != root / "volrisk" / "harness.py" or Path(candidate.__file__).resolve() != root / "volrisk" / "candidate.py":
        sys.exit("module path override")
    main()
