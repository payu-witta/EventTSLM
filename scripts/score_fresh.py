import os

os.environ["OMP_NUM_THREADS"] = "8"

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import axes, candidate, gpulock, harness

FOOTER = "Fresh axes: fresh universe, new-company transfer on shared historical dates, not a new calendar regime. Survivorship caveat: a present-day S&P 500 membership list selects firms that survived to 2026. Rows overlap in time and share market dates, so independent evidence is far smaller than n_rows."


def bad_cells(path):
    a = pd.read_parquet(path, columns=["close", "adj_close"]).to_numpy(float)
    return int((~(a > 0) | ~np.isfinite(a)).sum())


def nonfinite(a):
    return int((~np.isfinite(np.asarray(a, dtype=float))).sum())


def late_filers(events_path, tickers):
    tk, day = candidate.er_filings(events_path)
    first = pd.Series(day, index=tk).groupby(level=0).min().reindex(tickers)
    return sorted(t for t, d in first.items() if pd.isna(d) or d > pd.Timestamp("2015-01-01"))


def count_all(jobs, feats):
    t = sum(nonfinite(j["b"].panel[c].to_numpy()[j["rb"]][j["mb"]]) for j in jobs for c in ("rv_fwd", "y"))
    b = sum(nonfinite(df.to_numpy()) for j in jobs for df in (j["btr"], j["bva"]))
    return t, b, [nonfinite(x.to_numpy(float)) for x in feats]


def main():
    runs = root / "runs" / "volrisk"
    conf = runs / "fresh_confirmation"
    frozen = runs / "fresh_frozen"
    auth = root / "DONOTCOMMIT" / "fresh_authorized.txt"
    if harness.H != 5:
        sys.exit("fresh scoring is registered for the five-session horizon")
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
    if axes.git(root, "rev-parse", "HEAD") != hashes["head"]:
        sys.exit("head mismatch")
    if axes.git(root, "status", "--porcelain"):
        sys.exit("dirty tree")
    lines = [s.strip() for s in text.splitlines()]
    if f"head={hashes['head']}" not in lines or f"hashes_sha256={axes.sha(hp)}" not in lines:
        sys.exit("authorization does not pin the freeze")
    if (conf / "lock").exists() or (conf / "results.json").exists():
        sys.exit("fresh confirmation already read")
    names = [n for n in hashes.get("trials", []) if n not in axes.COMPARATORS]
    device = hashes.get("device")
    if not names or device not in ("cpu", "cuda"):
        sys.exit("frozen hashes lack trials or a device")
    bad = [k for k, v in hashes["files"].items() if not (root / k).is_file() or axes.sha(root / k) != v]
    if bad:
        sys.exit("hash mismatch: " + ", ".join(bad))
    rels = {n: f"runs/volrisk/frozen/config_{n}.json" for n in axes.COMPARATORS} | {n: f"runs/volrisk/fresh_frozen/config_{n}.json" for n in names}
    unpinned = [r for r in rels.values() if r not in hashes["files"]]
    if unpinned:
        sys.exit("configs not frozen: " + ", ".join(unpinned))
    rv = axes.load_script(root, "run_vol")
    cfgs, chash = axes.read_cfgs({n: root / r for n, r in rels.items()}, rv)
    if msg := axes.unsupported(cfgs):
        sys.exit(msg)
    a = bad_cells(root / "data" / "prices" / "raw.parquet")
    b = bad_cells(root / "data" / "prices" / "fresh" / "raw.parquet")
    print(f"pre-flight prices: bad cells {a} (50 tickers) {b} (fresh)")
    if a or b:
        sys.exit("pre-flight failed")
    if device == "cuda" and gpulock.LOCK.exists():
        sys.exit("gpu lock held")
    conf.mkdir(parents=True, exist_ok=True)
    try:
        with open(conf / "lock", "x") as f:
            f.write(datetime.now(timezone.utc).isoformat() + "\n")
    except FileExistsError:
        sys.exit("fresh confirmation already read")
    os.environ["VOLRISK_FRESH_CONFIRMATION"] = "1"
    os.environ["VOLRISK_CONFIRMATION"] = "0"
    axes.use_device(device)
    dev = axes.load_universe("dev", root)
    fresh = axes.load_universe("fresh", root, dev)
    jobs = axes.make_jobs(dev, [("F1", fresh, "2022"), ("F2", fresh, "folds")])
    t, nb, nf = count_all(jobs, [dev.X, fresh.X])
    print(f"pre-flight counts: targets {t} bases {nb} features50 {nf[0]} featuresfresh {nf[1]}")
    if t or nb:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (conf / f"preflight_failed_{stamp}.txt").write_text(f"targets {t}\nbases {nb}\nfeatures50 {nf[0]}\nfeaturesfresh {nf[1]}\n", encoding="utf-8")
        (conf / "lock").unlink()
        sys.exit("pre-flight failed")
    have = {}
    xs = {n: {u.kind: axes.trial_x(c, u, axes.backbone_features(c, u, device, conf, have)) for u in (dev, fresh)} for n, c in cfgs.items()}
    late = late_filers(fresh.events, fresh.wide["aclose"].columns)
    footer = FOOTER + " Tickers whose first Item 2.02 filing is after 2015-01-01 or missing (earnings-proximity features take the default 130 before it): " + (", ".join(late) or "none") + "."
    res, md = axes.write_axes(conf, rv, axes.load_script(root, "report_calm"), axes.score_axes(jobs, cfgs, xs), names, footer)
    res = {"horizon": harness.H, "head": hashes["head"], "primary": names[0], "secondaries": names[1:], "comparators": axes.COMPARATORS, "device": device, "config_hashes": chash, "frozen_files": hashes["files"], "cache_sha256": {k: v[1] for k, v in have.items()}, "late_filers": late} | res
    (conf / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item()) + "\n", encoding="utf-8")
    (conf / "tables.md").write_text("# Fresh universe read of " + ", ".join(names) + "\n\n" + md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit("no arguments accepted")
    if any(Path(m.__file__).resolve() != root / "volrisk" / (m.__name__.split(".")[-1] + ".py") for m in (harness, candidate, axes)):
        sys.exit("module path override")
    main()
