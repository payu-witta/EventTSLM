import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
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
from volrisk import candidate, harness

runs = root / "runs" / "volrisk"
ledger = root / "DONOTCOMMIT" / "trials.tsv"
LEDGER_COLS = ["trial", "hypothesis", "code_hash", "config_hash", "fold_qlike", "pooled_qlike", "interval", "runtime_s", "seed", "status", "note"]
TABLE_COLS = ["fold", "n_rows", "n_dates", "qlike", "rel_pct vs {ref}", "lo_pct", "hi_pct", "dm_t", "dm_p", "log_mse", "spearman", "sqrt_mae"]
FOOTER = "Rows overlap in time (five-session targets, stride 1) and share market dates across 50 tickers, so independent evidence is far smaller than n_rows."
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


def table_md(rows, ref="har_pooled"):
    out = ["| " + " | ".join(c.format(ref=ref) for c in TABLE_COLS) + " |", "|" + "---|" * len(TABLE_COLS)]
    for r in rows:
        cells = [r["fold"], str(r["n_rows"]), str(r["n_dates"])] + [fm.format(r[j]) for fm, j in zip(FMT, STAT_KEYS)]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n\n" + FOOTER + "\n"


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
    path = runs / f"incumbent_{chain}.json"
    first = not path.exists()
    ok = first or keep(rows, json.loads(path.read_text()))
    if ok:
        inc = {"name": name, "chain": chain, "overrides": overrides, "pooled_qlike": rows[-1]["qlike"], "fold_qlike": {r["fold"]: r["qlike"] for r in rows if r["fold"] != "pooled"}}
        path.write_text(json.dumps(inc, indent=2) + "\n")
    return ok, first


def info_note(info):
    return ",".join(f"{y}:" + "/".join(f"{k}={v}" for k, v in d.items()) for y, d in info.items())


def cmd_baselines(args):
    t0 = time.time()
    wide, panel, ext = load()
    todo = [f for f in harness.folds(panel) if f[0] in args.folds]
    out = runs / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    frames = {}
    for year, tr, va in todo:
        fc = harness.run_baselines(wide, panel, tr, va)
        fc.insert(0, "rv_fwd", panel["rv_fwd"].to_numpy()[va])
        fc.to_parquet(out / f"forecasts_{year}.parquet")
        frames[year] = fc
        print(f"fold {year}: {len(fc)} rows", flush=True)
    metrics = {c: eval_rows(frames, c, None if c == "har_pooled" else "har_pooled") for c in harness.COLS}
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
    X = candidate.features(wide, ext, panel, root / "data" / "events" / "events.parquet")[candidate.columns(cfg)]
    y = panel["y"].to_numpy()
    rv = panel["rv_fwd"].to_numpy()
    dates = panel.index.get_level_values("date")
    out = runs / "trials" / args.name
    frames = {}
    info = {}
    for year, tr, va in [f for f in harness.folds(panel) if f[0] in args.folds]:
        base = pd.read_parquet(runs / "baselines" / f"forecasts_{year}.parquet").loc[panel.index[va], ["har_pooled", "garch"]]
        f, info[str(year)] = candidate.fit_predict(X[tr], y[tr], rv[tr], dates[tr], X[va], cfg, args.seed, base)
        df = pd.DataFrame({"rv_fwd": rv[va], "cand": f}, index=panel.index[va])
        df.to_parquet(out / f"forecasts_{year}.parquet")
        df[["har_pooled", "garch"]] = base.to_numpy()
        frames[year] = df
        print(f"fold {year}: {info[str(year)]}", flush=True)
    rows = eval_rows(frames, "cand", "har_pooled")
    rows_g = eval_rows(frames, "cand", "garch")
    (out / "metrics.json").write_text(json.dumps({"rows": rows, "rows_garch": rows_g, "info": info}, indent=2, default=lambda o: o.item()) + "\n")
    (out / "table.md").write_text(f"# {args.name}\n\n## vs har_pooled\n\n{table_md(rows)}\n## vs garch\n\n{table_md(rows_g, 'garch')}", encoding="utf-8")
    print(table_md(rows))
    print(table_md(rows_g, "garch"))


def cmd_trial(args):
    out = runs / "trials" / args.name
    out.mkdir(parents=True)
    overrides = parse_sets(args.sets)
    cfg = candidate.merge(candidate.CONFIG, overrides)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    row = {"trial": args.name, "hypothesis": args.hypothesis, "code_hash": code_hash(), "config_hash": config_hash(cfg), "fold_qlike": "NA", "pooled_qlike": "NA", "interval": "NA", "seed": args.seed}
    head = git_head()
    cmd = [sys.executable, str(Path(__file__).resolve()), "_trial_child", "--name", args.name, "--seed", str(args.seed), "--config", str(out / "config.json"), "--folds"] + [str(f) for f in args.folds]
    t0 = time.time()
    err = ""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        (out / "stdout.txt").write_text(p.stdout, encoding="utf-8")
        if p.returncode:
            err = p.stderr or f"exit code {p.returncode}"
    except subprocess.TimeoutExpired:
        err = f"timeout after {TIMEOUT} s"
    row["runtime_s"] = round(time.time() - t0, 1)
    if err:
        (out / "crash.log").write_text(err, encoding="utf-8")
        row |= {"status": "crash", "note": f"head={head} chain={args.chain} see runs/volrisk/trials/{args.name}/crash.log"}
        append_ledger(ledger, row)
        print(f"{args.name}: crash")
        return
    res = json.loads((out / "metrics.json").read_text())
    rows = res["rows"]
    g = res["rows_garch"][-1]
    row["fold_qlike"], row["pooled_qlike"], row["interval"] = summary(rows)
    ok, first = judge(rows, args.chain, args.name, overrides)
    row |= {"status": "keep" if ok else "discard", "note": f"head={head} chain={args.chain} vs_garch={g['rel_pct']:.2f} [{g['lo_pct']:.2f},{g['hi_pct']:.2f}] info={info_note(res['info'])}" + (" first incumbent" if first else "")}
    append_ledger(ledger, row)
    print(f"{args.name}: {row['status']} pooled_qlike {row['pooled_qlike']} interval {row['interval']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines")
    b.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    b.add_argument("--note", default="")
    t = sub.add_parser("trial")
    t.add_argument("--name", required=True)
    t.add_argument("--hypothesis", required=True)
    t.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--chain", default="agent")
    t.add_argument("--set", dest="sets", action="append", default=[])
    c = sub.add_parser("_trial_child")
    c.add_argument("--name", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--folds", type=int, nargs="+", default=harness.FOLD_YEARS)
    c.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"baselines": cmd_baselines, "trial": cmd_trial, "_trial_child": cmd_child}[args.cmd](args)
