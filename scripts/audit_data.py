"""Audit local datasets without loading models, scoring splits or changing data."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import sys
from zipfile import BadZipFile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.audit import audit_actions, audit_cohort, audit_events, audit_prices, audit_sec_indexes
from pipeline.audit_artifacts import audit_action_windows, audit_arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", type=Path)
    ap.add_argument("--events", type=Path)
    ap.add_argument("--raw-prices", type=Path, help="fetch_prices raw.parquet, including corporate actions")
    ap.add_argument("--sec-raw", type=Path, help="cached SEC raw/filings directory for independent acceptance checks")
    ap.add_argument("--cohort", type=Path, help="cohort/examples.parquet")
    ap.add_argument("--arrays", type=Path, help="cohort/arrays.npz, checked against prices and cohort row order")
    ap.add_argument("--filings", type=Path, help="cohort/filings.parquet for source aggregation checks")
    ap.add_argument("--embeddings", type=Path, help="cohort/emb_<key>.npz for reconstructing pooled text vectors")
    ap.add_argument("--config", type=Path, default=Path("configs/pilot_continued.yaml"))
    ap.add_argument("--out", type=Path, default=Path("runs/leakage_audit/report.json"))
    ap.add_argument("--jump-threshold", type=float, default=0.30)
    args = ap.parse_args()
    if not 0 < args.jump_threshold < 1:
        ap.error("--jump-threshold must be between 0 and 1")
    if not any([args.prices, args.events, args.cohort, args.raw_prices]):
        ap.error("provide --prices and/or --events (and optionally --cohort)")
    if args.cohort and not args.prices:
        ap.error("--cohort requires --prices")
    if args.sec_raw and not args.events:
        ap.error("--sec-raw requires --events")
    if args.arrays and not args.cohort:
        ap.error("--arrays requires --cohort and --prices")
    if args.filings and not args.arrays:
        ap.error("--filings requires --arrays")
    if args.embeddings and not (args.arrays and args.filings):
        ap.error("--embeddings requires --arrays and --filings")
    inputs = [p for p in [args.prices, args.events, args.cohort, args.raw_prices, args.config,
                          args.arrays, args.filings, args.embeddings] if p is not None]
    if args.out.resolve() in {p.resolve() for p in inputs} or (args.sec_raw and args.out.resolve().is_relative_to(args.sec_raw.resolve())):
        ap.error("--out must not overwrite an input file or SEC source cache")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "inputs": {}, "findings": [],
              "checks_enabled": {"event_records": bool(args.events), "sec_source_timing": bool(args.sec_raw),
                                 "price_structure": bool(args.prices), "corporate_action_flags": bool(args.raw_prices),
                                 "cohort_consistency": bool(args.cohort),
                                 "corporate_action_windows": bool(args.cohort and args.raw_prices),
                                 "serialized_arrays": bool(args.arrays), "filing_aggregation": bool(args.arrays and args.filings),
                                 "pooled_embedding_values": bool(args.arrays and args.filings and args.embeddings)},
              "limitations": ["Adjusted prices reflect retrieval-time corporate actions, not a point-in-time snapshot.",
                              ("SEC timing checks compare supplied cached indexes; they do not establish earlier public availability from other sources."
                               if args.sec_raw else "SEC source timestamps were not independently checked; event checks use supplied metadata."),
                              "Large price moves are review flags; the audit never rewrites prices.",
                              "Action-window coverage is limited to vendor action flags in the supplied raw prices.",
                              "Embedding-cache consistency does not re-run the encoder or authenticate its source text/model revision.",
                              "Zero errors covers enabled checks only; disabled checks and remaining warnings are not clearance."]}
    frames = {}
    for name in ["prices", "events", "cohort", "raw_prices", "filings"]:
        path = getattr(args, name)
        if path is None:
            continue
        if not path.is_file():
            ap.error(f"missing {name} file: {path}")
        try:
            frames[name] = pd.read_parquet(path)
        except Exception as exc:
            ap.error(f"cannot read {name} parquet {path}: {exc}")
        report["inputs"][name] = {"path": str(path), "rows": len(frames[name]),
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if "events" in frames:
        report["findings"].extend(audit_events(frames["events"]))
    if args.sec_raw:
        if not args.sec_raw.is_dir():
            ap.error(f"missing SEC cache directory: {args.sec_raw}")
        indexes = sorted(p for p in args.sec_raw.glob("*/index.htm*") if p.is_file())
        fingerprint = hashlib.sha256()
        for path in indexes:
            fingerprint.update(str(path.relative_to(args.sec_raw)).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        report["inputs"]["sec_raw"] = {"path": str(args.sec_raw), "indexes": len(indexes), "sha256": fingerprint.hexdigest()}
        report["findings"].extend(audit_sec_indexes(frames["events"], args.sec_raw))
    if "prices" in frames:
        report["findings"].extend(audit_prices(frames["prices"], args.jump_threshold))
    if "raw_prices" in frames:
        report["findings"].extend(audit_actions(frames["raw_prices"]))
    if "cohort" in frames:
        try:
            config = yaml.safe_load(args.config.read_text())
            needed = {"context_len", "horizons", "splits", "donor_days", "donor_seed", "swap_seeds"}
            if not isinstance(config, dict) or (needed - set(config)):
                raise ValueError(f"config must be a mapping containing {sorted(needed)}")
            if not isinstance(config["context_len"], int) or config["context_len"] < 1:
                raise ValueError("context_len must be a positive integer")
            if not isinstance(config["horizons"], list) or not config["horizons"] or any(not isinstance(h, int) or h < 1 for h in config["horizons"]):
                raise ValueError("horizons must be a nonempty list of positive integers")
            if not isinstance(config["splits"], dict) or not config["splits"]:
                raise ValueError("splits must be a nonempty mapping of date bounds")
            for bounds in config["splits"].values():
                if not isinstance(bounds, list) or len(bounds) != 2 or pd.Timestamp(bounds[0]) > pd.Timestamp(bounds[1]):
                    raise ValueError("each split must have ordered start/end dates")
            if not isinstance(config["swap_seeds"], list) or not isinstance(config["donor_days"], int) or config["donor_days"] < 0:
                raise ValueError("swap_seeds must be a list and donor_days a nonnegative integer")
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            ap.error(f"cannot read cohort config {args.config}: {exc}")
        report["inputs"]["config"] = {"path": str(args.config), "sha256": hashlib.sha256(args.config.read_bytes()).hexdigest()}
        report["findings"].extend(audit_cohort(frames["cohort"], frames["prices"], config))
        if "raw_prices" in frames:
            report["findings"].extend(audit_action_windows(frames["cohort"], frames["prices"], frames["raw_prices"], config))
        if args.arrays:
            with ExitStack() as stack:
                archives = {}
                for name in ["arrays", "embeddings"]:
                    path = getattr(args, name)
                    if path is None:
                        continue
                    if not path.is_file():
                        ap.error(f"missing {name} file: {path}")
                    try:
                        archive = np.load(path, allow_pickle=False)
                        if not isinstance(archive, np.lib.npyio.NpzFile):
                            ap.error(f"{name} must be an NPZ archive: {path}")
                        archives[name] = stack.enter_context(archive)
                    except (OSError, ValueError, BadZipFile, EOFError) as exc:
                        ap.error(f"cannot read {name}: {exc}")
                    report["inputs"][name] = {"path": str(path), "keys": archive.files,
                                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                try:
                    report["findings"].extend(audit_arrays(frames["cohort"], frames["prices"], archives["arrays"], config,
                                                           filings=frames.get("filings"), embeddings=archives.get("embeddings")))
                except (OSError, ValueError, BadZipFile, EOFError) as exc:
                    ap.error(f"cannot read serialized cohort artifacts: {exc}")
    report["errors"] = sum(f["severity"] == "error" for f in report["findings"])
    report["warnings"] = sum(f["severity"] == "warning" for f in report["findings"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['errors']} errors, {report['warnings']} warnings; {args.out}")
    return int(report["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
