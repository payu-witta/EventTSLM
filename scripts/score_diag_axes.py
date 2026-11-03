import os

os.environ["OMP_NUM_THREADS"] = "8"

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import axes, gpulock, harness

FOOTER = "D04: development read on exposed tickers, not a confirmation. Rows overlap in time and share market dates, so independent evidence is far smaller than n_rows."


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args(argv)
    runs = root / "runs" / "volrisk"
    out = runs / "diag_axes" / args.name
    if harness.H != 5:
        sys.exit("diag axes are registered for the five-session horizon")
    if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", s) for s in [args.name] + args.trials):
        sys.exit("bad name")
    if len(set(args.trials)) != len(args.trials) or set(args.trials) & set(axes.COMPARATORS):
        sys.exit("duplicate or comparator trial names")
    if axes.git(root, "status", "--porcelain"):
        sys.exit("dirty tree")
    if out.exists():
        sys.exit("diag axes run already exists")
    paths = {n: runs / "frozen" / f"config_{n}.json" for n in axes.COMPARATORS} | {n: runs / "trials" / n / "config.json" for n in args.trials}
    missing = [p.relative_to(root).as_posix() for p in paths.values() if not p.is_file()]
    if missing:
        sys.exit("missing configs: " + ", ".join(missing))
    rv = axes.load_script(root, "run_vol")
    cfgs, hashes = axes.read_cfgs(paths, rv)
    if bad := axes.unsupported(cfgs):
        sys.exit(bad)
    if args.device == "cuda" and gpulock.LOCK.exists():
        sys.exit("gpu lock held")
    head = axes.git(root, "rev-parse", "HEAD")
    out.mkdir(parents=True)
    (out / "started").write_text(datetime.now(timezone.utc).isoformat() + "\n" + f"head={head}\n")
    os.environ["VOLRISK_CONFIRMATION"] = "1"
    axes.use_device(args.device)
    t0 = time.time()
    dev = axes.load_universe("dev", root)
    hold = axes.load_universe("holdout", root, dev)
    jobs = axes.make_jobs(dev, [("holdout_folds", hold, "folds"), ("dev50_2022", dev, "2022"), ("holdout_2022", hold, "2022")])
    have = {}
    xs = {n: {u.kind: axes.trial_x(c, u, axes.backbone_features(c, u, args.device, out, have)) for u in (dev, hold)} for n, c in cfgs.items()}
    res, text = axes.write_axes(out, rv, axes.load_script(root, "report_calm"), axes.score_axes(jobs, cfgs, xs), args.trials, FOOTER)
    shas = {k: v[1] for k, v in have.items()}
    res = {"name": args.name, "horizon": harness.H, "head": head, "hypothesis": args.hypothesis, "comparators": axes.COMPARATORS, "trials": args.trials, "config_hashes": hashes, "cache_sha256": shas} | res
    (out / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item()) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(f"# Diagnostic axes {args.name}\n\n" + text, encoding="utf-8")
    digest = axes.sha(out / "results.json")
    for n in args.trials:
        fq, pq, iv = rv.summary(res["axes"]["holdout_folds"][f"{n} vs u009"])
        pct = {a: res["axes"][a][f"{n} vs u009"][-1]["rel_pct"] for a in ("dev50_2022", "holdout_2022")}
        am = res["amendment1"]["holdout_folds"][n]
        caches = ",".join(f"{k}:{v[:12]}" for k, v in shas.items() if k.split("/", 1)[1] in axes.needs(cfgs[n]))
        note = f"head={head} diag_axes={args.name} vs_u009 calm={am['calm_vs_ref']['rel_pct']:.2f} y2020={am['regime_vs_ref']['rel_pct']:.2f} dev50_2022={pct['dev50_2022']:.2f} holdout_2022={pct['holdout_2022']:.2f} results_sha256={digest}" + (f" caches={caches}" if caches else "")
        rv.append_ledger(root / "DONOTCOMMIT" / "trials.tsv", {"trial": n, "hypothesis": args.hypothesis, "code_hash": rv.code_hash(), "config_hash": hashes[n], "fold_qlike": fq, "pooled_qlike": pq, "interval": iv, "runtime_s": round(time.time() - t0, 1), "seed": 0, "status": "diagnostic", "note": note})
    print(text)


if __name__ == "__main__":
    main()
