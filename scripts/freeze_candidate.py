import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]

CFG = "runs/volrisk/frozen/config.json"
FILES = ["volrisk/harness.py", "volrisk/candidate.py", "scripts/run_vol.py", "scripts/score_confirmation.py", CFG, "data/prices/raw.parquet", "data/prices/holdout/raw.parquet", "data/prices/external/vix.parquet", "data/prices/external/gspc.parquet", "data/events/events.parquet", "data/events/holdout_events.parquet"]
BAD_MODELS = {"har_vix", "resid_lgb"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_head():
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return p.stdout.strip() or "nogit"


def main(trial):
    src = root / "runs" / "volrisk" / "trials" / trial / "config.json"
    out = root / "runs" / "volrisk" / "frozen"
    if out.exists():
        sys.exit("frozen already exists")
    cfg = json.loads(src.read_text())
    if cfg["extras"]["ticker_id"] or cfg["model"] in BAD_MODELS:
        sys.exit(f"{trial} uses ticker identity and cannot be frozen")
    files = {f: sha(src if f == CFG else root / f) for f in FILES}
    out.mkdir(parents=True)
    shutil.copyfile(src, root / CFG)
    meta = {"trial": trial, "head": git_head(), "utc": datetime.now(timezone.utc).isoformat(), "files": files}
    (out / "hashes.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"froze {trial}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True)
    main(ap.parse_args().trial)
