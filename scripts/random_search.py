import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
GROUPS = ["range", "gap_signed", "volume", "market", "vix", "calendar", "since_er"]
EXTRAS = ["ticker_id", "semivar", "quarticity", "to_er_est"]
GRID = {
    "params.num_leaves": [15, 31, 63, 127],
    "params.min_data_in_leaf": [100, 300, 500, 1000, 2000],
    "params.learning_rate": [0.01, 0.03, 0.05, 0.1],
    "params.lambda_l2": [0.0, 1.0, 5.0, 20.0],
    "params.feature_fraction": [0.5, 0.7, 0.8, 1.0]
}


def draw(n, seed=2026):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        o = {"loss": ["l2", "gamma"][int(rng.integers(2))]}
        while True:
            g = rng.integers(0, 2, len(GROUPS))
            if g.sum() >= 2:
                break
        o |= {f"groups.{k}": bool(v) for k, v in zip(GROUPS, g)}
        o |= {f"extras.{k}": bool(rng.integers(2)) for k in EXTRAS}
        o |= {k: v[int(rng.integers(len(v)))] for k, v in GRID.items()}
        out.append(o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfgs = [{"name": f"r{k:03d}", "overrides": o} for k, o in enumerate(draw(args.n), 1)]
    path = root / "runs" / "volrisk" / "random_configs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfgs, indent=2) + "\n")
    print(f"wrote {path}")
    if args.dry_run:
        return
    runner = str(Path(__file__).resolve().with_name("run_vol.py"))
    for k, c in enumerate(cfgs, 1):
        cmd = [sys.executable, runner, "trial", "--name", c["name"], "--chain", "random", "--folds", "2017", "2018", "2019", "--hypothesis", f"random control draw {k}"]
        for key, v in c["overrides"].items():
            cmd += ["--set", f"{key}={json.dumps(v)}"]
        p = subprocess.run(cmd, cwd=root)
        if p.returncode:
            sys.exit(f"runner failed on {c['name']} with exit code {p.returncode}")


if __name__ == "__main__":
    main()
