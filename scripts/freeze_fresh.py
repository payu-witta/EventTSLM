import argparse
import importlib.metadata as md
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import axes, harness, tsfm

COMP = [f"runs/volrisk/frozen/config_{n}.json" for n in axes.COMPARATORS]
OTHER = ["pipeline/data.py", "scripts/run_vol.py", "scripts/cache_tsfm.py", "scripts/report_calm.py", "scripts/score_fresh.py", "scripts/freeze_fresh.py"]
DATA = ["data/prices/raw.parquet", "data/prices/closes.parquet", "data/prices/manifest.json", "data/prices/external/vix.parquet", "data/prices/external/gspc.parquet", "data/prices/external/manifest.json", "data/events/events.parquet", "data/events/manifest.json", "configs/fresh_universe.txt"]
FRESH = ["data/prices/fresh/raw.parquet", "data/prices/fresh/closes.parquet", "data/prices/fresh/manifest.json", "data/events/fresh_events.parquet", "data/events/fresh_manifest.json"]
BAD_MODELS = {"har_vix", "resid_lgb", "gru"}


def main(trial, secondaries, device):
    names = [trial] + secondaries
    out = root / "runs" / "volrisk" / "fresh_frozen"
    if out.exists():
        sys.exit("fresh_frozen already exists")
    if len(set(names)) != len(names):
        sys.exit("duplicate trial names")
    if set(names) & set(axes.COMPARATORS):
        sys.exit("comparator names cannot be trials")
    if axes.git(root, "status", "--porcelain"):
        sys.exit("dirty tree")
    cfg_rel = {n: f"runs/volrisk/fresh_frozen/config_{n}.json" for n in names}
    srcs = {cfg_rel[n]: root / "runs" / "volrisk" / "trials" / n / "config.json" for n in names}
    rels = list(cfg_rel.values()) + COMP + axes.git(root, "ls-files", "volrisk").split() + OTHER + DATA + FRESH
    paths = {f: srcs.get(f, root / f) for f in rels}
    missing = [p.relative_to(root).as_posix() for p in paths.values() if not p.is_file()]
    if missing:
        sys.exit("missing inputs: " + ", ".join(missing))
    for n in names:
        cfg = json.loads(srcs[cfg_rel[n]].read_text())
        if cfg.get("extras", {}).get("ticker_id") or cfg.get("model") in BAD_MODELS:
            sys.exit(f"{n} uses ticker identity or an unsupported model")
    backbones = {"chronos2": {"repo": tsfm.REPO, "revision": tsfm.REVISION, "package": md.version("chronos-forecasting")}, "exaone": {"repo": tsfm.EXAONE_REPO, "revision": tsfm.EXAONE_REVISION, "package": md.version("exaone-forecast")}}
    out.mkdir(parents=True)
    for rel, src in srcs.items():
        shutil.copyfile(src, root / rel)
    files = {f: axes.sha(root / f) for f in rels}
    meta = {"horizon": harness.H, "head": axes.git(root, "rev-parse", "HEAD"), "trials": names, "device": device, "utc": datetime.now(timezone.utc).isoformat(), "backbones": backbones, "files": files}
    (out / "hashes.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"froze {', '.join(names)}")
    print(f"head={meta['head']}")
    print(f"hashes_sha256={axes.sha(out / 'hashes.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True)
    ap.add_argument("--secondary", nargs="*", default=[])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = ap.parse_args()
    main(args.trial, args.secondary, args.device)
