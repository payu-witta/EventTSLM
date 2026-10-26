import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from pipeline.audit_artifacts import audit_action_windows, audit_arrays
from pipeline.earnings import sha
from pipeline.events import cal


def fixture():
    idx = cal.sessions_in_range("2022-03-01", "2022-05-31")
    p = pd.DataFrame({"T": np.arange(len(idx)) + 100.0, "HON": np.arange(len(idx)) + 200.0}, index=idx)
    origins = pd.to_datetime(["2022-04-11", "2022-04-12"])
    times = pd.to_datetime(["2022-04-11 12:00Z", "2022-04-12 12:00Z"])
    ex = pd.DataFrame({"ticker": ["T", "HON"], "origin": origins, "split": ["train", "train"],
                       "n": [2, 1], "first_avail": pd.to_datetime(["2022-04-11 10:00Z", "2022-04-12 12:00Z"]),
                       "latest_avail": times, "close": pd.DatetimeIndex(cal.closes.loc[origins]),
                       "minutes": [480.0, 480.0], "exhibit": [0.5, 1.0], "tokens": [8, 7],
                       "accessions": ["f1;f2", "f3"], "shas": ["a;b", "c"],
                       "id": ["T-2022-04-11", "HON-2022-04-12"], "content": [sha("a;b"), sha("c")],
                       "donor_1000": [-1, 0], "has_donor": [False, True], "candidates": [0, 1]})
    cfg = {"context_len": 5, "horizons": [2, 5], "donor_days": 90, "donor_seed": 1000, "swap_seeds": [],
           "splits": {"train": ["2022-03-01", "2022-04-22"], "val": ["2022-05-02", "2022-05-31"]}}
    context, target = [], []
    for ticker, origin in zip(ex.ticker, ex.origin):
        pos = idx.get_loc(origin)
        context.append(p[ticker].iloc[pos - 4:pos + 1].to_numpy())
        target.append(p[ticker].iloc[pos + 1:pos + 6].to_numpy())
    arrays = {"context": np.array(context, dtype=np.float32), "target": np.array(target, dtype=np.float32),
              "u": np.log1p(np.array([[2, 480, 0, 8], [1, 480, 0, 7]], dtype=np.float64)),
              "z": np.array([[1 / np.sqrt(2), 1 / np.sqrt(2), 0], [-1, 0, 0]], dtype=np.float32)}
    arrays["u"][:, 2] = [0.5, 1.0]  # exhibit fraction is not log transformed
    filings = pd.DataFrame({"ticker": ["T", "T", "HON"], "origin": origins[[0, 0, 1]],
                            "available_at": pd.to_datetime(["2022-04-11 10:00Z", "2022-04-11 12:00Z", "2022-04-12 12:00Z"]),
                            "accession": ["f1", "f2", "f3"], "source": ["exhibit", "primary", "exhibit"],
                            "ntok": [3, 5, 7], "sha": ["a", "b", "c"]})
    embeddings = {"sha": np.array(["c", "a", "b"]), "ntok": np.array([7, 3, 5]),
                  "x": np.array([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)}
    return ex, p, cfg, arrays, filings, embeddings


def codes(findings):
    return {f["code"] for f in findings}


@pytest.mark.parametrize("offset,context,labels", [(-4, False, []), (-3, True, []), (0, True, []),
                                                  (1, False, [2, 5]), (2, False, [2, 5]),
                                                  (3, False, [5]), (5, False, [5]), (6, False, [])])
def test_action_boundary_inclusion_and_each_label_horizon(offset, context, labels):
    ex, p, cfg, *_ = fixture()
    ex = ex.iloc[:1]
    origin_pos = p.index.get_loc(ex.iloc[0].origin)
    date = p.index[origin_pos + offset]
    raw = pd.DataFrame({"ticker": ["T"], "date": [date], "splits": [0.5]})
    findings = audit_action_windows(ex, p, raw, cfg)
    if not context and not labels:
        assert findings == []
    else:
        assert len(findings) == 1
        f = findings[0]
        assert f["severity"] == "warning" and f["row"] == 0
        assert f["crosses_context"] is context and f["label_horizons"] == labels
        assert f["action_date"] == str(date.date())


def test_actions_are_ticker_specific_and_duplicate_flags_do_not_duplicate_windows():
    ex, p, cfg, *_ = fixture()
    raw = pd.DataFrame({"ticker": ["HON", "HON", "OTHER"],
                        "date": pd.to_datetime(["2022-04-11"] * 3), "splits": [0.5, 0.5, 2.0]})
    found = audit_action_windows(ex, p, raw, cfg)
    assert len(found) == 1 and found[0]["row"] == 1 and found[0]["ticker"] == "HON"


def test_action_audit_rejects_incomplete_windows_and_non_session_actions():
    ex, p, cfg, *_ = fixture()
    raw = pd.DataFrame({"ticker": ["T"], "date": pd.to_datetime(["2022-04-10"]), "splits": [2.0]})
    assert "action_not_session" in codes(audit_action_windows(ex, p, raw, cfg))
    ex.loc[0, "origin"] = p.index[0]
    assert "action_window_bounds" in codes(audit_action_windows(ex, p, raw, cfg))


def test_reconstructs_all_arrays_from_shuffled_source_rows_and_hash_keyed_cache():
    ex, p, cfg, arrays, filings, embeddings = fixture()
    assert audit_arrays(ex, p, arrays, cfg, filings=filings.iloc[::-1], embeddings=embeddings) == []


@pytest.mark.parametrize("name", ["context", "target", "u", "z"])
def test_reordered_arrays_cannot_pass(name):
    ex, p, cfg, arrays, filings, embeddings = fixture()
    arrays[name] = arrays[name][::-1]
    findings = audit_arrays(ex, p, arrays, cfg, filings=filings, embeddings=embeddings)
    assert any(f["code"] == "array_source_mismatch" and f["array"] == name for f in findings)


def test_missing_embedding_provenance_is_explicit_and_metadata_tampering_detected():
    ex, p, cfg, arrays, filings, _ = fixture()
    assert "embedding_provenance_unchecked" in codes(audit_arrays(ex, p, arrays, cfg))
    ex.loc[0, "tokens"] += 1
    findings = audit_arrays(ex, p, arrays, cfg, filings=filings)
    assert {"cohort_source_mismatch", "array_source_mismatch"} <= codes(findings)


def test_missing_bad_dtype_and_nonfinite_arrays_fail():
    ex, p, cfg, arrays, *_ = fixture()
    arrays.pop("target")
    arrays["context"] = arrays["context"].astype(np.float64)
    arrays["z"][0, 0] = np.nan
    arrays["u"] = arrays["u"][:1]
    assert {"array_schema", "array_dtype", "invalid_array", "array_shape"} <= codes(audit_arrays(ex, p, arrays, cfg))


def test_missing_duplicate_embedding_hash_and_token_mismatch():
    ex, p, cfg, arrays, filings, embeddings = fixture()
    embeddings["sha"][0] = "missing"
    assert "missing_embedding" in codes(audit_arrays(ex, p, arrays, cfg, filings=filings, embeddings=embeddings))
    embeddings["sha"][0] = "a"
    assert "invalid_embedding_cache" in codes(audit_arrays(ex, p, arrays, cfg, filings=filings, embeddings=embeddings))
    embeddings["sha"][0] = "c"
    embeddings["ntok"][0] = 99
    assert "filing_tokens_mismatch" in codes(audit_arrays(ex, p, arrays, cfg, filings=filings, embeddings=embeddings))


def test_missing_or_duplicate_source_filings_fail():
    ex, p, cfg, arrays, filings, embeddings = fixture()
    f = filings[filings.ticker == "T"]
    assert "missing_source_example" in codes(audit_arrays(ex, p, arrays, cfg, filings=f, embeddings=embeddings))
    f = pd.concat([filings, filings.iloc[:1]])
    assert "duplicate_source_filing" in codes(audit_arrays(ex, p, arrays, cfg, filings=f, embeddings=embeddings))


def test_cli_checks_npz_without_overwriting_sources(tmp_path):
    ex, p, cfg, arrays, filings, embeddings = fixture()
    ex.to_parquet(tmp_path / "examples.parquet")
    p.to_parquet(tmp_path / "prices.parquet")
    filings.to_parquet(tmp_path / "filings.parquet")
    np.savez(tmp_path / "arrays.npz", **arrays)
    np.savez(tmp_path / "emb.npz", **embeddings)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_data.py"
    args = [sys.executable, str(script), "--prices", str(tmp_path / "prices.parquet"),
            "--cohort", str(tmp_path / "examples.parquet"), "--arrays", str(tmp_path / "arrays.npz"),
            "--filings", str(tmp_path / "filings.parquet"), "--embeddings", str(tmp_path / "emb.npz"),
            "--config", str(tmp_path / "config.yaml")]
    output = tmp_path / "report.json"
    run = subprocess.run(args + ["--out", str(output)], capture_output=True)
    assert run.returncode == 0, run.stderr.decode() + run.stdout.decode()
    report = json.loads(output.read_text())
    assert report["errors"] == report["warnings"] == 0
    assert report["checks_enabled"]["pooled_embedding_values"]
    assert not report["checks_enabled"]["sec_source_timing"]
    before = hashlib.sha256((tmp_path / "arrays.npz").read_bytes()).hexdigest()
    refused = subprocess.run(args + ["--out", str(tmp_path / "arrays.npz")], capture_output=True)
    assert refused.returncode == 2
    assert hashlib.sha256((tmp_path / "arrays.npz").read_bytes()).hexdigest() == before
    (tmp_path / "emb.npz").write_text("not an archive")
    malformed = subprocess.run(args + ["--out", str(output)], capture_output=True)
    assert malformed.returncode == 2 and b"Traceback" not in malformed.stderr
    (tmp_path / "filings.parquet").write_text("not a parquet")
    malformed = subprocess.run(args + ["--out", str(output)], capture_output=True)
    assert malformed.returncode == 2 and b"Traceback" not in malformed.stderr
