import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = "0" if os.environ.get("VOLRISK_DEVICE") == "cuda" else ""

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import candidate, gpulock, harness

runs = root / "runs" / "volrisk"
ledger = root / "DONOTCOMMIT" / "trials.tsv"
LEDGER_COLS = ["trial", "hypothesis", "code_hash", "config_hash", "fold_qlike", "pooled_qlike", "interval", "runtime_s", "seed", "status", "note"]
TABLE_COLS = ["fold", "n_rows", "n_dates", "qlike", "rel_pct vs {ref}", "lo_pct", "hi_pct", "dm_t", "dm_p", "log_mse", "spearman", "sqrt_mae"]
FOOTER = "Rows overlap in time (five-session targets, stride 1) and share market dates across 50 tickers, so independent evidence is far smaller than n_rows."
NESTED_FOOTER = "46 holdout tickers over development dates: shares market dates with development and with the 2020 diagnosis, cross-sectional generalization only. Rows overlap in time, independent evidence is far smaller than n_rows."
STAT_KEYS = ["qlike", "rel_pct", "lo_pct", "hi_pct", "dm_t", "dm_p", "log_mse", "spearman", "sqrt_mae"]
FMT = ["{:.6f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.4f}", "{:.5f}", "{:.4f}", "{:.6f}"]
TIMEOUT = 600


def code_hash():
    b = b"".join((root / f).read_bytes() for f in ["volrisk/harness.py", "volrisk/candidate.py", "scripts/run_vol.py"])
    return hashlib.sha256(b).hexdigest()[:12]


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def parse_sets(items):
    out = {}
    for s in items:
        k, v = s.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def git_head():
    p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True)
    return p.stdout.strip() or "nogit"


def append_ledger(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if harness.H != 5:
        row = row | {"note": f"{row['note']} h={harness.H}"}
    lines = []
    if not path.exists() or path.stat().st_size == 0:
        lines.append("\t".join(LEDGER_COLS))
    lines.append("\t".join(" ".join(str(row[k]).split()) for k in LEDGER_COLS))
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def load():
    wide = harness.load_wide(root / "data" / "prices" / "raw.parquet")
    panel = harness.dev_panel(harness.build_panel(wide))
    ext = harness.load_external(root / "data" / "prices" / "external", wide["close"].index)
    return wide, panel, ext


def eval_rows(frames, col, ref=None):
    rows = []
    for k, df in list(frames.items()) + [("pooled", pd.concat(frames.values()))]:
        d = df.index.get_level_values("date").to_numpy()
        rv = df["rv_fwd"].to_numpy()
        f = df[col].to_numpy()
        if ref is None:
            s = {"qlike": harness.qlike(rv, f), "rel_pct": 0.0, "log_mse": harness.log_mse(rv, f), "spearman": harness.date_spearman(d, rv, f), "sqrt_mae": harness.sqrt_mae(rv, f)}
        else:
            s = harness.compare(d, rv, f, df[ref].to_numpy())
        rows.append({"fold": str(k), "n_rows": len(df), "n_dates": len(np.unique(d))} | {j: s.get(j, float("nan")) for j in STAT_KEYS})
    return rows


def table_md(rows, ref="har_pooled", footer=FOOTER):
    out = ["| " + " | ".join(c.format(ref=ref) for c in TABLE_COLS) + " |", "|" + "---|" * len(TABLE_COLS)]
    for r in rows:
        cells = [r["fold"], str(r["n_rows"]), str(r["n_dates"])] + [fm.format(r[j]) for fm, j in zip(FMT, STAT_KEYS)]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n\n" + footer + "\n"


def both_md(name, rows, rows_g, footer=FOOTER):
    return f"# {name}\n\n## vs har_pooled\n\n{table_md(rows, footer=footer)}\n## vs garch\n\n{table_md(rows_g, 'garch', footer)}"


def summary(rows):
    fq = ",".join(f"{r['fold']}:{r['qlike']:.6f}" for r in rows if r["fold"] != "pooled")
    pooled = rows[-1]
    return fq, f"{pooled['qlike']:.6f}", f"{pooled['lo_pct']:.2f}..{pooled['hi_pct']:.2f}"


def keep(rows, inc):
    fr = [r for r in rows if r["fold"] != "pooled"]
    w = np.array([r["n_rows"] for r in fr], dtype=float)
    q = np.array([r["qlike"] for r in fr])
    iq = np.array([inc["fold_qlike"][r["fold"]] for r in fr])
    pooled = (w * q).sum() / w.sum()
    pooled_inc = (w * iq).sum() / w.sum()
    return bool((pooled_inc - pooled) / pooled_inc > 0.001 and (q > iq).sum() <= 1)


def judge(rows, chain, name, overrides):
    path = runs / f"incumbent_{chain}{harness.HSUF}.json"
    first = not path.exists()
    ok = first or keep(rows, json.loads(path.read_text()))
    if ok:
        inc = {"name": name, "chain": chain, "overrides": overrides, "pooled_qlike": rows[-1]["qlike"], "fold_qlike": {r["fold"]: r["qlike"] for r in rows if r["fold"] != "pooled"}}
        path.write_text(json.dumps(inc, indent=2) + "\n")
    return ok, first


def info_note(info):
    return ",".join(f"{y}:" + "/".join(f"{k}={v}" for k, v in d.items()) for y, d in info.items())


def nested_pass(rows, rows_g):
    wins = sum(r["rel_pct"] < 0 for r in rows_g if r["fold"] != "pooled")
    return wins, bool(wins >= 4 and rows_g[-1]["hi_pct"] < 0 and rows[-1]["hi_pct"] < 0)


def load_bases(year, panel, tr, va, cfg):
    tp = runs / f"bases{harness.HSUF}" / f"train_{year}.parquet"
    vp = runs / f"bases{harness.HSUF}" / f"val_{year}.parquet"
    if tp.exists() and vp.exists():
        return pd.read_parquet(tp).loc[panel.index[tr]], pd.read_parquet(vp).loc[panel.index[va]]
    if cfg.get("base") or cfg.get("blend_with"):
        raise FileNotFoundError(f"missing {tp} or {vp}, run the bases subcommand first")
    return None, pd.read_parquet(runs / f"baselines{harness.HSUF}" / f"forecasts_{year}.parquet").loc[panel.index[va], ["har_pooled", "garch"]]


def load_cache(name, index, what):
    path = runs / "tsfm" / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    S = pd.read_parquet(path).reindex(index)
    miss = int(S.isna().all(axis=1).sum())
    if miss:
        raise ValueError(f"{miss} panel {what} missing from {path.name}")
    return S, path


def cmd_bases(args):
    wide, panel, ext = load()
    out = runs / f"bases{harness.HSUF}"
    out.mkdir(parents=True, exist_ok=True)
    X = candidate.features(wide, ext, panel, root / "data" / "events" / "events.parquet")
    for year, tr, va in [f for f in harness.folds(panel) if f[0] in args.folds]:
        n = len(harness.garch_bad)
        b_tr, b_va = harness.bases(wide, panel, tr, va, X)
        b_tr.to_parquet(out / f"train_{year}.parquet")
        b_va.to_parquet(out / f"val_{year}.parquet")
        with open(out / "garch_log.txt", "a", encoding="utf-8") as f:
            f.write("".join(f"{y} {t}\n" for y, t in harness.garch_bad[n:]))
        print(f"fold {year}: {len(b_tr)} train rows, {len(b_va)} val rows", flush=True)
    print(f"wrote {out}")


def cmd_baselines(args):
    t0 = time.time()
    wide, panel, ext = load()
    todo = [f for f in harness.folds(panel) if f[0] in args.folds]
    out = runs / f"baselines{harness.HSUF}"
    out.mkdir(parents=True, exist_ok=True)
    X = candidate.features(wide, ext, panel, root / "data" / "events" / "events.parquet")
    frames = {}
    for year, tr, va in todo:
        fc = harness.run_baselines(wide, panel, tr, va, X)
        fc.insert(0, "rv_fwd", panel["rv_fwd"].to_numpy()[va])
        fc.to_parquet(out / f"forecasts_{year}.parquet")
        frames[year] = fc
        print(f"fold {year}: {len(fc)} rows", flush=True)
    cols = [c for c in next(iter(frames.values())).columns if c != "rv_fwd"]
    metrics = {c: eval_rows(frames, c, None if c == "har_pooled" else "har_pooled") for c in cols}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    md = "# Baselines\n\n" + "\n".join(f"## {c}\n\n{table_md(rows)}" for c, rows in metrics.items())
    (out / "table.md").write_text(md, encoding="utf-8")
    (out / "garch_log.txt").write_text("".join(f"{y} {t}\n" for y, t in harness.garch_bad), encoding="utf-8")
    secs = round(time.time() - t0, 1)
    for c, rows in metrics.items():
        fq, pq, iv = summary(rows)
        note = f"head={git_head()} shared run of all baselines"
        if c == "garch":
            note += f" nonconverged={len(harness.garch_bad)}"
        if args.note:
            note += " " + args.note
        append_ledger(ledger, {"trial": f"baseline_{c}", "hypothesis": "protocol baseline", "code_hash": code_hash(), "config_hash": config_hash(candidate.CONFIG), "fold_qlike": fq, "pooled_qlike": pq, "interval": "NA" if c == "har_pooled" else iv, "runtime_s": secs, "seed": 0, "status": "baseline", "note": note})
    print(f"wrote {out}")


def cmd_child(args):
    cfg = json.loads(Path(args.config).read_text())
    wide, panel, ext = load()
    X = candidate.features(wide, ext, panel, root / "data" / "events" / "events.parquet")
    y = panel["y"].to_numpy()
    rv = panel["rv_fwd"].to_numpy()
    dates = panel.index.get_level_values("date")
    tick = panel.index.get_level_values("ticker").to_numpy()
    if cfg["groups"]["tsfm"]:
        Z = load_cache(cfg["tsfm"]["cache"], panel.index, "rows")[0]
        X = X.join(candidate.tsfm_features(Z, "ltsfm_").set_axis(candidate.GROUPS["tsfm"], axis=1))
    if cfg["groups"]["tsfm_mkt"]:
        for name, col in zip([cfg["tsfm"]["mkt_cache"], cfg["tsfm"]["vix_cache"]], candidate.GROUPS["tsfm_mkt"]):
            M = load_cache(name, dates.unique(), "dates")[0]
            X = X.assign(**{col: candidate.tsfm_features(M, "m_")["m_med"].reindex(dates).to_numpy()})
    X = X[candidate.columns(cfg)]
    S = candidate.sequences(wide, ext, panel, cfg["gru"]["window"]) if cfg["model"] == "gru" else None
    if cfg["model"] in ("tsfm", "emb"):
        S, path = load_cache(cfg[cfg["model"]]["cache"], panel.index, "rows")
        S = S.astype("float32")
        sha = json.loads(path.with_suffix(".json").read_text())["sha256"][:12]
    out = runs / f"trials{harness.HSUF}" / args.name
    frames = {}
    info = {}
    for year, tr, va in [f for f in harness.folds(panel) if f[0] in args.folds]:
        base_tr, base_va = load_bases(year, panel, tr, va, cfg)
        seq = {} if S is None else {"S_tr": S[tr], "S_va": S[va]}
        f, info[str(year)] = candidate.fit_predict(X[tr], y[tr], rv[tr], dates[tr], X[va], cfg, args.seed, base_va=base_va, base_tr=base_tr, tk_tr=tick[tr], tk_va=tick[va], **seq)
        if cfg["model"] in ("tsfm", "emb"):
            info[str(year)]["cache_sha"] = sha
        df = pd.DataFrame({"rv_fwd": rv[va], "cand": f}, index=panel.index[va])
        df.to_parquet(out / f"forecasts_{year}.parquet")
        df[["har_pooled", "garch"]] = base_va[["har_pooled", "garch"]].to_numpy()
        frames[year] = df
        print(f"fold {year}: {info[str(year)]}", flush=True)
    rows = eval_rows(frames, "cand", "har_pooled")
    rows_g = eval_rows(frames, "cand", "garch")
    (out / "metrics.json").write_text(json.dumps({"rows": rows, "rows_garch": rows_g, "info": info}, indent=2, default=lambda o: o.item()) + "\n")
    (out / "table.md").write_text(both_md(args.name, rows, rows_g), encoding="utf-8")
    print(table_md(rows))
    print(table_md(rows_g, "garch"))


def cmd_nested(args):
    os.environ["VOLRISK_HOLDOUT_DEV"] = "1"
    out = runs / f"nested_holdout{harness.HSUF}" / args.name
    if out.exists():
        sys.exit(f"{out} exists")
    for year in args.folds:
        tp = runs / f"bases{harness.HSUF}" / f"train_{year}.parquet"
        if not tp.exists():
            raise FileNotFoundError(f"missing {tp}, run the bases subcommand first")
    t0 = time.time()
    overrides = parse_sets(args.sets)
    cfg = candidate.merge(candidate.CONFIG, overrides)
    cols = candidate.columns(cfg)
    wide, panel, ext = load()
    X = candidate.features(wide, ext, panel, root / "data" / "events" / "events.parquet")[cols]
    y = panel["y"].to_numpy()
    rv = panel["rv_fwd"].to_numpy()
    dates = panel.index.get_level_values("date")
    wide_h = harness.load_holdout_dev(root / "data" / "prices" / "holdout" / "raw.parquet", wide["close"].index)
    panel_h = harness.dev_panel(harness.build_panel(wide_h))
    X_h = candidate.features(wide_h, ext, panel_h, root / "data" / "events" / "holdout_events.parquet", market_wide=wide)[cols]
    both = pd.concat([panel, panel_h])
    tr50 = {year: tr for year, tr, _ in harness.folds(panel, args.folds)}
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    frames = {}
    info = {}
    for year, tr_h, va_h in harness.folds(panel_h, args.folds):
        tr = tr50[year]
        fc = harness.run_baselines(wide_h, panel_h, tr_h, va_h)
        fc["lgb_har"] = harness.bl_lgb_har(both, np.r_[tr, np.zeros(len(panel_h), bool)], np.r_[np.zeros(len(panel), bool), va_h])
        base_tr = pd.read_parquet(runs / f"bases{harness.HSUF}" / f"train_{year}.parquet").loc[panel.index[tr]]
        base_va = harness.bases(wide_h, panel_h, tr_h, va_h)[1]
        f, info[str(year)] = candidate.fit_predict(X[tr], y[tr], rv[tr], dates[tr], X_h[va_h], cfg, args.seed, base_va=base_va, base_tr=base_tr)
        df = pd.concat([pd.DataFrame({"rv_fwd": panel_h["rv_fwd"].to_numpy()[va_h], "cand": f}, index=panel_h.index[va_h]), fc], axis=1)
        df.to_parquet(out / f"forecasts_{year}.parquet")
        frames[year] = df
        print(f"fold {year}: {info[str(year)]}", flush=True)
    rows = eval_rows(frames, "cand", "har_pooled")
    rows_g = eval_rows(frames, "cand", "garch")
    wins, ok = nested_pass(rows, rows_g)
    (out / "metrics.json").write_text(json.dumps({"rows": rows, "rows_garch": rows_g, "info": info, "wins_vs_garch": int(wins), "pass": ok}, indent=2, default=lambda o: o.item()) + "\n")
    (out / "table.md").write_text(both_md(args.name, rows, rows_g, NESTED_FOOTER), encoding="utf-8")
    g = rows_g[-1]
    fq, pq, iv = summary(rows)
    note = f"head={git_head()} chain=nested_holdout vs_garch={g['rel_pct']:.2f} [{g['lo_pct']:.2f},{g['hi_pct']:.2f}] wins_vs_garch={wins} pass={str(ok).lower()} info={info_note(info)}"
    append_ledger(ledger, {"trial": args.name, "hypothesis": args.hypothesis, "code_hash": code_hash(), "config_hash": config_hash(cfg), "fold_qlike": fq, "pooled_qlike": pq, "interval": iv, "runtime_s": round(time.time() - t0, 1), "seed": args.seed, "status": "nested", "note": note})
    print(table_md(rows, footer=NESTED_FOOTER))
    print(table_md(rows_g, "garch", NESTED_FOOTER))
    print(f"{args.name}: pass={str(ok).lower()} wins_vs_garch={wins}")


def cmd_trial(args):
    cuda = getattr(args, "device", "cpu") == "cuda"
    if cuda and gpulock.LOCK.exists():
        print("gpu lock held")
        print(gpulock.LOCK.read_text(encoding="utf-8"))
        sys.exit(1)
    out = runs / f"trials{harness.HSUF}" / args.name
    out.mkdir(parents=True)
    overrides = parse_sets(args.sets)
    cfg = candidate.merge(candidate.CONFIG, overrides)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    row = {"trial": args.name, "hypothesis": args.hypothesis, "code_hash": code_hash(), "config_hash": config_hash(cfg), "fold_qlike": "NA", "pooled_qlike": "NA", "interval": "NA", "seed": args.seed}
    head = git_head()
    cmd = [sys.executable, str(Path(__file__).resolve()), "_trial_child", "--name", args.name, "--seed", str(args.seed), "--config", str(out / "config.json"), "--folds"] + [str(f) for f in args.folds]
    tag = f" timeout={args.timeout}" if args.timeout != TIMEOUT else ""
    env = os.environ | {"VOLRISK_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": "0"} if cuda else None
    lock = gpulock.gpu(f"trial {args.name}", args.timeout / 60) if cuda else contextlib.nullcontext()
    t0 = time.time()
    err = ""
    try:
        with lock:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
        (out / "stdout.txt").write_text(p.stdout, encoding="utf-8")
        if p.returncode:
            err = p.stderr or f"exit code {p.returncode}"
    except subprocess.TimeoutExpired:
        err = f"timeout after {args.timeout} s"
    except RuntimeError as e:
        print(e)
        sys.exit(1)
    row["runtime_s"] = round(time.time() - t0, 1)
    if cuda:
        tag += f" device=cuda gpu_min={row['runtime_s'] / 60:.1f}"
    if err:
        (out / "crash.log").write_text(err, encoding="utf-8")
        row |= {"status": "crash", "note": f"head={head} chain={args.chain} see runs/volrisk/trials{harness.HSUF}/{args.name}/crash.log" + tag}
        append_ledger(ledger, row)
        print(f"{args.name}: crash")
        return
    res = json.loads((out / "metrics.json").read_text())
    rows = res["rows"]
    g = res["rows_garch"][-1]
    row["fold_qlike"], row["pooled_qlike"], row["interval"] = summary(rows)
    ok, first = judge(rows, args.chain, args.name, overrides)
    row |= {"status": "keep" if ok else "discard", "note": f"head={head} chain={args.chain} vs_garch={g['rel_pct']:.2f} [{g['lo_pct']:.2f},{g['hi_pct']:.2f}] info={info_note(res['info'])}" + (" first incumbent" if first else "") + tag}
    append_ledger(ledger, row)
    print(f"{args.name}: {row['status']} pooled_qlike {row['pooled_qlike']} interval {row['interval']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines")
    b.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    b.add_argument("--note", default="")
    bs = sub.add_parser("bases")
    bs.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    n = sub.add_parser("nested_holdout")
    n.add_argument("--name", required=True)
    n.add_argument("--hypothesis", required=True)
    n.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--set", dest="sets", action="append", default=[])
    t = sub.add_parser("trial")
    t.add_argument("--name", required=True)
    t.add_argument("--hypothesis", required=True)
    t.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--chain", default="agent")
    t.add_argument("--timeout", type=int, default=TIMEOUT)
    t.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    t.add_argument("--set", dest="sets", action="append", default=[])
    c = sub.add_parser("_trial_child")
    c.add_argument("--name", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    c.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"baselines": cmd_baselines, "bases": cmd_bases, "trial": cmd_trial, "nested_holdout": cmd_nested, "_trial_child": cmd_child}[args.cmd](args)
