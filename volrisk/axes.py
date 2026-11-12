import copy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from contextlib import nullcontext
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from volrisk import candidate, gpulock, harness, tsfm

COMPARATORS = ["u009", "u030"]
REFS = COMPARATORS + ["har_cal", "garch", "har_pooled"]
BASES = harness.COLS + ["har_cal", "har_range"]
CACHE = re.compile(r"(chronos2rand|chronos2|exaone)(?:_(emb|emblast))?_(lpk1|lrv1|mkt|vix)_c([0-9]+)(?:_s([0-9]+))?")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(root, *a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True, env=env).stdout.strip()


def truncate(wide, idx):
    out = {}
    for k, w in wide.items():
        w = w.reindex(idx)
        if w.isna().any().any():
            raise ValueError(f"missing cells in {k}")
        out[k] = w
    return out


def load_script(root, name):
    spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def use_device(device):
    os.environ["VOLRISK_DEVICE"] = device
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if device == "cuda" else ""


def needs(cfg):
    names = []
    if cfg["groups"]["tsfm"]:
        names.append(cfg["tsfm"]["cache"])
    if cfg["groups"]["tsfm_mkt"]:
        names += [cfg["tsfm"]["mkt_cache"], cfg["tsfm"]["vix_cache"]]
    if cfg["model"] in ("tsfm", "emb"):
        names.append(cfg[cfg["model"]]["cache"])
    return list(dict.fromkeys(names))


def read_cfgs(paths, rv):
    raw = {n: json.loads(Path(p).read_text()) for n, p in paths.items()}
    cfgs = {}
    for n, c in raw.items():
        cfgs[n] = copy.deepcopy(candidate.CONFIG)
        for k, v in c.items():
            cfgs[n][k] = cfgs[n][k] | v if isinstance(v, dict) and k in cfgs[n] else v
    return cfgs, {n: rv.config_hash(c) for n, c in raw.items()}


def unsupported(cfgs):
    bad = [f"{n} uses ticker identity" for n, c in cfgs.items() if c["extras"]["ticker_id"] or c["model"] in ("har_vix", "resid_lgb")]
    bad += [f"{n} is a gru, not supported" for n, c in cfgs.items() if c["model"] == "gru"]
    bad += [f"{n} needs cache {m}, which cannot be built" for n, c in cfgs.items() for m in needs(c) if not CACHE.fullmatch(m)]
    return ", ".join(bad)


def load_universe(kind, root, dev=None):
    d = root / "data"
    if kind == "dev":
        wide = harness.load_wide(d / "prices" / "raw.parquet")
        ext = harness.load_external(d / "prices" / "external", wide["close"].index)
        idx = wide["close"].index
        idx = idx[idx <= ext[["vix_close", "spx_close"]].dropna().index[-1]]
        wide, ext, mkt = truncate(wide, idx), ext.reindex(idx), None
    else:
        path = d / "prices" / kind / "raw.parquet"
        raw = harness.load_holdout(path) if kind == "holdout" else harness.load_fresh(path, root / "DONOTCOMMIT" / "fresh_reads.log")
        wide, ext, mkt = truncate(raw, dev.wide["close"].index), dev.ext, dev.wide
    events = d / "events" / ("events.parquet" if kind == "dev" else f"{kind}_events.parquet")
    panel = harness.build_panel(wide)
    X = candidate.features(wide, ext, panel, events, market_wide=mkt)
    return SimpleNamespace(kind=kind, root=root, wide=wide, ext=ext, mkt=mkt, panel=panel, X=X, events=events)


def parse(name):
    bb, kind, series, ctx, seed = CACHE.fullmatch(name).groups()
    return bb, series, int(ctx), int(seed or 0), kind is not None


def cache_name(bb, series, ctx, seed, kind):
    return f"{bb}_{kind + '_' if kind else ''}{series}_c{ctx}{'_s' + str(seed) if seed else ''}"


def run_one(cm, u, device, bb, series, ctx, seed, emb):
    market = series in cm.MARKET
    panel = u.panel[~u.panel.index.get_level_values("date").duplicated()].droplevel("ticker") if market else u.panel
    vals = cm.series(u.mkt if market and u.mkt is not None else u.wide, series).to_numpy()
    pos = panel["pos"].to_numpy()
    col = np.zeros(len(pos), dtype=int) if market else u.wide["aclose"].columns.get_indexer(panel.index.get_level_values("ticker"))
    if bb == "exaone":
        model = tsfm.load_exaone(device)
    elif bb == "chronos2rand":
        model = tsfm.random_chronos2(device, seed)
    else:
        model = tsfm.load_chronos2(device)
    if bb == "exaone":
        arr, levels, mean, last = cm.forecast_exaone(model, vals, pos, col, ctx, 256, emb)
    elif emb:
        mean, last = cm.embeddings(model, vals, pos, col, ctx, 256)
    else:
        arr, levels = cm.forecast(model, vals, pos, col, ctx, 256)
    if emb:
        cols = [f"e{i}" for i in range(mean.shape[1])]
        return {"emb": pd.DataFrame(mean, index=panel.index, columns=cols), "emblast": pd.DataFrame(last, index=panel.index, columns=cols)}
    return {None: pd.DataFrame(arr, index=panel.index, columns=cm.col_names(levels))}


def cache_key(cm, u, series, name):
    return f"{'market' if series in cm.MARKET else u.kind}/{name}"


def backbone_features(cfg, u, device, out, have):
    cm = load_script(u.root, "cache_tsfm")
    keys = {n: cache_key(cm, u, parse(n)[1], n) for n in needs(cfg)}
    todo = sorted({parse(n) for n, k in keys.items() if k not in have})
    if todo:
        (out / "tsfm").mkdir(parents=True, exist_ok=True)
        lock = gpulock.gpu(f"axes caches {u.kind}", ceil(3 * len(todo) + len(todo) * len(u.panel) / 9000)) if device == "cuda" else nullcontext()
        with lock:
            for spec in todo:
                for kind, df in run_one(cm, u, device, *spec).items():
                    key = cache_key(cm, u, spec[1], cache_name(*spec[:4], kind))
                    path = out / "tsfm" / (key.replace("/", "_") + ".parquet")
                    df.to_parquet(path)
                    have[key] = (pd.read_parquet(path).reindex(df.index), sha(path))
    return {n: have[k][0] for n, k in keys.items()}


def trial_x(cfg, u, frames):
    X = u.X
    dates = u.panel.index.get_level_values("date")
    if cfg["groups"]["tsfm"]:
        X = X.join(candidate.tsfm_features(frames[cfg["tsfm"]["cache"]], "ltsfm_").set_axis(candidate.GROUPS["tsfm"], axis=1))
    if cfg["groups"]["tsfm_mkt"]:
        for name, c in zip([cfg["tsfm"]["mkt_cache"], cfg["tsfm"]["vix_cache"]], candidate.GROUPS["tsfm_mkt"]):
            X = X.assign(**{c: candidate.tsfm_features(frames[name], "m_")["m_med"].reindex(dates).to_numpy()})
    S = frames[cfg[cfg["model"]]["cache"]].astype("float32") if cfg["model"] in ("tsfm", "emb") else None
    return X[candidate.columns(cfg)], S


def split(u):
    dates = u.panel.index.get_level_values("date")
    return u.panel.index.isin(harness.dev_panel(u.panel).index), np.asarray(dates >= pd.Timestamp(harness.DEV_END))


def make_jobs(a, targets):
    jobs = []
    dv_a, cf_a = split(a)
    pa = a.panel[dv_a]
    base_a = None
    for axis, b, kind in targets:
        dv_b, cf_b = split(b)
        if kind == "2022":
            if base_a is None:
                base_a = harness.bases(a.wide, a.panel, dv_a, cf_a, a.X)
            bva = base_a[1] if b is a else harness.bases(b.wide, b.panel, dv_b, cf_b, b.X)[1]
            jobs.append({"axis": axis, "key": "2022", "a": a, "b": b, "ra": np.ones(len(a.panel), bool), "ma": dv_a, "rb": np.ones(len(b.panel), bool), "tb": dv_b, "mb": cf_b, "btr": base_a[0], "bva": bva})
            continue
        pb = b.panel[dv_b]
        for (y, tr, va), (_, trb, vab) in zip(harness.folds(pa), harness.folds(pb)):
            btr = harness.bases(a.wide, pa, tr, va, a.X[dv_a])[0]
            bva = harness.bases(b.wide, pb, trb, vab, b.X[dv_b])[1]
            jobs.append({"axis": axis, "key": str(y), "a": a, "b": b, "ra": dv_a, "ma": tr, "rb": dv_b, "tb": trb, "mb": vab, "btr": btr, "bva": bva})
    return jobs


def fit_axis(job, cfg, xa, xb):
    (Xa, Sa), (Xb, Sb) = xa, xb
    ra, ma, rb, mb = job["ra"], job["ma"], job["rb"], job["mb"]
    pa, pb = job["a"].panel[ra], job["b"].panel[rb]
    seq = {} if Sa is None else {"S_tr": Sa[ra][ma], "S_va": Sb[rb][mb]}
    tk_tr = pa.index.get_level_values("ticker").to_numpy()[ma]
    tk_va = pb.index.get_level_values("ticker").to_numpy()[mb]
    return candidate.fit_predict(Xa[ra][ma], pa["y"].to_numpy()[ma], pa["rv_fwd"].to_numpy()[ma], pa.index.get_level_values("date")[ma], Xb[rb][mb], cfg, 0, base_va=job["bva"], base_tr=job["btr"], tk_tr=tk_tr, tk_va=tk_va, **seq)[0]


def baselines_axis(job):
    a, b = job["a"], job["b"]
    pb = b.panel[job["rb"]]
    df = harness.run_baselines(b.wide, pb, job["tb"], job["mb"], b.X[job["rb"]])
    if a is not b:
        pa = a.panel[job["ra"]]
        p = pd.concat([pa, pb])
        train = np.r_[job["ma"], np.zeros(len(pb), bool)]
        val = np.r_[np.zeros(len(pa), bool), job["mb"]]
        df["lgb_har"] = harness.bl_lgb_har(p, train, val)
    return df


def score_axes(jobs, cfgs, xs):
    parts = {}
    for j in jobs:
        df = baselines_axis(j)
        for i, (n, cfg) in enumerate(cfgs.items()):
            df.insert(i, f"cand_{n}", fit_axis(j, cfg, xs[n][j["a"].kind], xs[n][j["b"].kind]))
        df.insert(0, "rv_fwd", j["b"].panel[j["rb"]]["rv_fwd"].to_numpy()[j["mb"]])
        parts.setdefault(j["axis"], []).append(df)
    return {k: pd.concat(v) for k, v in parts.items()}


def col(df, n):
    return f"cand_{n}" if f"cand_{n}" in df else n


def by_year(df):
    return {str(y): g for y, g in df.groupby(df.index.get_level_values("date").year)}


def amendment(rc, df, names, footer):
    ys = harness.FOLD_YEARS
    g = {y: d for y, d in df.groupby(df.index.get_level_values("date").year)}
    rv = {y: g[y]["rv_fwd"] for y in ys}
    fc = {n: {y: g[y][col(df, n)] for y in ys} for n in names}
    groups = {"calm": [y for y in ys if y != 2020], "regime": [2020], "all": ys}
    res = {n: rc.stats(rv, fc, n, {"ref": "u009", "ref2": "har_cal"}, groups) for n in names}
    lines = ["| " + " | ".join(rc.HEAD) + " |", "|" + "---|" * len(rc.HEAD)] + [rc.row(n, res[n]) for n in names]
    return res, "### calm folds, 2020 and five-fold pooled (ref = u009, ref2 = har_cal)\n\n" + "\n".join(lines) + "\n\n" + footer + "\n"


def write_axes(out, rv, rc, axes, trials, footer):
    specs = [(m, r) for m in COMPARATORS + trials for r in REFS if r != m] + [(b, "har_pooled") for b in BASES if b != "har_pooled"] + [("har_pooled", None)]
    res = {"forecasts_sha256": {}, "tickers": {}, "origins": {}, "axes": {}, "amendment1": {}}
    md = []
    for name, df in axes.items():
        fn = f"forecasts_{name}.parquet"
        df.to_parquet(out / fn)
        dates = df.index.get_level_values("date")
        res["forecasts_sha256"][fn] = sha(out / fn)
        res["tickers"][name] = int(df.index.get_level_values("ticker").nunique())
        res["origins"][name] = [str(dates.min().date()), str(dates.max().date())]
        by = by_year(df)
        md.append(f"## {name} ({res['tickers'][name]} tickers)\n")
        if list(by) == [str(y) for y in harness.FOLD_YEARS]:
            res["amendment1"][name], text = amendment(rc, df, trials + COMPARATORS + ["har_cal"], footer)
            md.append(text)
        res["axes"][name] = {}
        for m, r in specs:
            rows = rv.eval_rows(by, col(df, m), r and col(df, r))
            label = m if r is None else f"{m} vs {r}"
            res["axes"][name][label] = rows
            md += [f"### {label}\n", rv.table_md(rows, r or "har_pooled", footer)]
    res["garch_nonconverged"] = [list(x) for x in harness.garch_bad]
    return res, "\n".join(md)
