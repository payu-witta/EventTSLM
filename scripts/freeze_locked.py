import sys

if __name__ == "__main__" and len(sys.argv) > 1:
    sys.exit("no arguments accepted")

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from surprise import locked


def main():
    out = root / locked.HASHES
    if out.exists():
        sys.exit("hashes.json already exists")
    if locked.git(root, "status", "--porcelain"):
        sys.exit("dirty tree")
    paths = locked.frozen_paths(root)
    missing = [p for p in paths if not (root / p).is_file()]
    if missing:
        sys.exit("missing inputs: " + ", ".join(missing))
    rec = {"head": locked.git(root, "rev-parse", "HEAD"), "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "files": locked.hash_files(root, paths), "model_set": locked.model_set(), "quarters": locked.QUARTERS}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(rec, indent=2) + "\n").encode())
    print(f"froze {len(paths)} files")
    print(f"head={rec['head']}")
    print(f"hashes_sha256={hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
