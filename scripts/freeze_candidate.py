import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from volrisk import harness

OTHER = ["pipeline/data.py", "scripts/run_vol.py", "scripts/freeze_candidate.py", "scripts/score_confirmation.py"]
DATA = ["data/prices/raw.parquet", "data/prices/holdout/raw.parquet", "data/prices/external/vix.parquet", "data/prices/external/gspc.parquet", "data/events/events.parquet", "data/events/holdout_events.parquet"]
BAD_MODELS = {"har_vix", "resid_lgb"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True, env=env).stdout.strip()


def main(trial, secondaries):
    names = [trial] + secondaries
    suf = harness.HSUF
    out = root / "runs" / "volrisk" / f"frozen{suf}"
    if out.exists():
        sys.exit("frozen already exists")
    if len(set(names)) != len(names):
        sys.exit("duplicate trial names")
    if git("status", "--porcelain"):
        sys.exit("dirty tree")
    tracked = git("ls-files", "volrisk").split()
    if not tracked:
        sys.exit("no tracked files under volrisk")
    cfg_rel = {n: f"runs/volrisk/frozen{suf}/config_{n}.json" for n in names}
    srcs = {cfg_rel[n]: root / "runs" / "volrisk" / f"trials{suf}" / n / "config.json" for n in names}
    rels = tracked + OTHER + list(cfg_rel.values()) + DATA
    paths = {f: srcs.get(f, root / f) for f in rels}
    missing = [p.relative_to(root).as_posix() for p in paths.values() if not p.is_file()]
    if missing:
        sys.exit("missing inputs: " + ", ".join(missing))
    for n in names:
        cfg = json.loads(srcs[cfg_rel[n]].read_text())
        if cfg["extras"]["ticker_id"] or cfg["model"] in BAD_MODELS:
            sys.exit(f"{n} uses ticker identity and cannot be frozen")
    files = {f: sha(p) for f, p in paths.items()}
    out.mkdir(parents=True)
    for rel, src in srcs.items():
        shutil.copyfile(src, root / rel)
    meta = {"horizon": harness.H, "trial": trial, "secondaries": secondaries, "head": git("rev-parse", "HEAD"), "utc": datetime.now(timezone.utc).isoformat(), "files": files}
    (out / "hashes.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"froze {', '.join(names)}")
    print(f"head={meta['head']}")
    print(f"hashes_sha256={sha(out / 'hashes.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True)
    ap.add_argument("--secondary", nargs="*", default=[])
    args = ap.parse_args()
    main(args.trial, args.secondary)
