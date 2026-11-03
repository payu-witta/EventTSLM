import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys

if __name__ == "__main__" and len(sys.argv) > 1:
    sys.exit("no arguments accepted")

import hashlib
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from surprise import candidate, harness, locked
from surprise import text as stext

WINDOW = ("2022-01-01", "2026-06-30")
NOTE = {"core": "Core universe: descriptive only, the paired-interval half-width is about 3 points."}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def frozen_head(frozen, head):
    if frozen == head:
        return True
    try:
        return locked.git(root, "rev-parse", "HEAD^") == frozen and locked.git(root, "diff", "--name-only", "HEAD^", "HEAD").split() == [locked.HASHES]
    except subprocess.CalledProcessError:
        return False


def gate():
    auth = root / "DONOTCOMMIT" / "locked_authorized.txt"
    if not auth.is_file():
        sys.exit("not authorized: DONOTCOMMIT/locked_authorized.txt is missing")
    lines = [s.strip() for s in auth.read_text(encoding="utf-8").splitlines()]
    if not any(s.startswith("head=") for s in lines) or not any(s.startswith("hashes_sha256=") for s in lines):
        sys.exit("not authorized: the authorization file lacks the head= and hashes_sha256= lines")
    hp = root / locked.HASHES
    if not hp.is_file():
        sys.exit("no frozen hashes: runs/surprise/locked_frozen/hashes.json is missing")
    head = locked.git(root, "rev-parse", "HEAD")
    if f"head={head}" not in lines:
        sys.exit("authorization head line does not match HEAD")
    if f"hashes_sha256={locked.file_sha(hp)}" not in lines:
        sys.exit("authorization hashes_sha256 line does not match hashes.json")
    rec = json.loads(hp.read_text(encoding="utf-8"))
    if not frozen_head(rec["head"], head):
        sys.exit("head mismatch: HEAD is not the frozen head")
    if locked.git(root, "status", "--porcelain"):
        sys.exit("dirty tree")
    paths = locked.frozen_paths(root)
    have = {p: locked.file_sha(root / p) for p in paths if (root / p).is_file()}
    bad = [p for p in paths if p not in have or rec["files"].get(p) != have[p]] + ["extra " + p for p in rec["files"] if p not in paths]
    if bad:
        sys.exit("hash mismatch: " + ", ".join(bad))
    if rec.get("model_set") != locked.model_set() or rec.get("quarters") != locked.QUARTERS:
        sys.exit("frozen model set or quarters differ from the code")
    if (root / "runs" / "surprise" / "locked_confirmation" / "results.json").exists():
        sys.exit("already read: runs/surprise/locked_confirmation/results.json exists")
    log = root / "DONOTCOMMIT" / "test_access.log"
    if log.is_file() and any(r.split("\t")[-1] == "granted" for r in log.read_text(encoding="utf-8").splitlines()):
        sys.exit("already read: the access log holds a granted line")
    if (root / "runs" / "surprise" / "UNLOCK").exists():
        sys.exit("stale runs/surprise/UNLOCK exists")
    return rec, head


def preflight():
    data = {}
    for u in locked.UNIVERSES:
        try:
            blocks, meta, text = locked.load_universe(root, u, u == "sp500")
            idx = harness.window(meta, *WINDOW)
            n = locked.counts(meta, idx)
            if n != locked.EXPECTED[u]:
                sys.exit(f"pre-flight failed: {u} counts {n} differ from the registered {locked.EXPECTED[u]}")
            locked.quarter_jobs(meta, locked.QUARTERS, idx)
        except (ValueError, OSError) as e:
            sys.exit(f"pre-flight failed: {u}: {e}")
        print(f"pre-flight {u}: rows {n['rows']} firms {n['firms']} quarters {n['quarters']}")
        data[u] = (blocks, meta, text, idx)
    return data


def unlocked(metas):
    path = root / "runs" / "surprise" / "UNLOCK"
    tok = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    got = {}
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(tok + "\n")
        token = hashlib.sha256(tok.encode()).hexdigest()
        for u, meta in metas.items():
            got[u] = harness.chrono_test(meta, token)
    finally:
        path.unlink(missing_ok=True)
    return got


def main():
    rec, head = gate()
    print(f"frozen files verified: {len(rec['files'])}")
    data = preflight()
    start = now()
    got = unlocked({u: d[1] for u, d in data.items()})
    conf = root / "runs" / "surprise" / "locked_confirmation"
    conf.mkdir(parents=True, exist_ok=True)
    res = {"head": head, "frozen_head": rec["head"], "hashes_sha256": locked.file_sha(root / locked.HASHES), "start_utc": start, "frozen_files": rec["files"], "model_set": rec["model_set"], "quarters": rec["quarters"], "universes": {}}
    md = ["# Locked read of the numerical model set", ""]
    for u, (blocks, meta, text, idx) in data.items():
        if not np.array_equal(got[u], idx):
            raise RuntimeError(f"{u}: the guarded window differs from the pre-flight window")
        jobs = locked.quarter_jobs(meta, locked.QUARTERS, got[u])
        frame, _ = locked.score_universe(u, blocks, meta, jobs, locked.model_names(text is not None), text)
        secs = frame.attrs.pop("secs")
        tabs = locked.tables(frame, meta)
        if u != "sp500":
            tabs["readings"] = {"p1": None, "p2": None}
        path = conf / f"predictions_{u}.parquet"
        frame.to_parquet(path, index=False)
        res["universes"][u] = {"counts": locked.counts(meta, got[u]), "tables": tabs, "seconds": secs, "predictions": path.name, "predictions_sha256": locked.file_sha(path)}
        md.append(locked.render(tabs, u, NOTE.get(u, "")))
    res["primary"] = {"universe": "sp500", **res["universes"]["sp500"]["tables"]["readings"]}
    res["end_utc"] = now()
    (conf / "tables.md").write_text("\n".join(md), encoding="utf-8")
    tmp = conf / "results.tmp"
    tmp.write_text(json.dumps(res, indent=2, default=lambda o: o.item()) + "\n", encoding="utf-8")
    os.replace(tmp, conf / "results.json")
    print("\n".join(md))


def check_modules():
    if Path(harness.ROOT).resolve() != root:
        sys.exit("module path override")
    for m in (harness, candidate, stext, locked):
        if Path(m.__file__).resolve() != root / "surprise" / (m.__name__.split(".")[-1] + ".py"):
            sys.exit("module path override")


if __name__ == "__main__":
    check_modules()
    main()
