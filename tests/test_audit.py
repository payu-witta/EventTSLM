import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.audit import audit_actions, audit_cohort, audit_events, audit_prices, audit_sec_indexes
from pipeline.events import cal, check_causal, first_origin, load_events


def events(available="2022-04-11 16:46:15", origin="2022-04-12"):
    # SEC 0001193125-22-101751 was accepted after the April 11 close.
    return pd.DataFrame({"ticker": ["T"], "event_id": ["0001193125-22-101751"],
                         "available_at": pd.DatetimeIndex([available], tz="America/New_York"),
                         "origin": pd.to_datetime([origin])})


def codes(findings):
    return {f["code"] for f in findings}


def prices():
    idx = cal.sessions_in_range("2022-03-01", "2022-05-31")
    return pd.DataFrame({"T": np.arange(len(idx)) + 100.0, "HON": np.arange(len(idx)) + 200.0}, index=idx)


def test_t_closing_filing_cannot_enter_april_11_context():
    assert audit_events(events()) == []
    findings = audit_events(events(origin="2022-04-11"))
    assert codes(findings) == {"event_after_origin_close"}
    assert findings[0]["expected_origin"] == "2022-04-12"


def test_hon_preopen_filing_can_enter_june_29_context():
    ev = events("2026-06-29 06:41:22", "2026-06-29").assign(ticker="HON", event_id="0000773840-26-000084")
    assert audit_events(ev) == []


@pytest.mark.parametrize("when,want", [("2023-11-24 13:00:00", "2023-11-24"),
                                      ("2023-11-24 13:00:01", "2023-11-27"),
                                      ("2023-03-13 16:00:01", "2023-03-14")])
def test_exchange_close_not_fixed_utc_hour(when, want):
    assert audit_events(events(when, want)) == []


def test_raw_events_detect_conflicts_before_loader_deduplicates(tmp_path):
    ev = pd.concat([events(), events(origin="2022-04-11")], ignore_index=True)
    assert "conflicting_event_id" in codes(audit_events(ev))
    path = tmp_path / "e.parquet"
    ev.to_parquet(path)
    with pytest.raises(ValueError, match="conflicting"):
        load_events(path)
    assert "duplicate_event_id" in codes(audit_events(pd.concat([events(), events()])))


@pytest.mark.parametrize("value", [pd.NaT, pd.Timestamp("2022-04-11 12:00")])
def test_invalid_availability_fails_closed(tmp_path, value):
    ev = events().assign(available_at=value)
    assert "invalid_available_at" in codes(audit_events(ev))
    ev.to_parquet(tmp_path / "e.parquet")
    with pytest.raises(ValueError, match="timezone-aware"):
        load_events(tmp_path / "e.parquet")
    with pytest.raises(ValueError):
        check_causal(ev)
    with pytest.raises(ValueError):
        first_origin(ev.available_at)


def test_availability_cannot_precede_sec_acceptance(tmp_path):
    ev = events().assign(accepted_at=pd.DatetimeIndex(["2022-04-11 17:00"], tz="America/New_York"))
    assert "available_before_accepted" in codes(audit_events(ev))
    ev.to_parquet(tmp_path / "e.parquet")
    with pytest.raises(ValueError, match="precedes"):
        load_events(tmp_path / "e.parquet")


def test_outside_calendar_and_invalid_origin_are_explicit():
    assert "event_outside_calendar" in codes(audit_events(events("1990-01-01", "2022-04-12")))
    assert "invalid_origin" in codes(audit_events(events(origin="2022-04-10")))


def test_price_audit_does_not_bridge_missing_data_or_call_actions_leaks():
    p = prices()
    assert audit_prices(p) == []
    p.iloc[2, 0] = np.nan
    p.iloc[3:, 0] *= 2
    findings = audit_prices(p)
    assert codes(findings) == {"missing_prices"}
    p.iloc[2, 0] = 102
    assert "large_price_move" in codes(audit_prices(p))
    assert all(f["severity"] == "warning" for f in audit_prices(p))
    raw = pd.DataFrame({"date": p.index[:2], "ticker": ["T", "HON"], "splits": [2.0, 0.5]})
    assert codes(audit_actions(raw)) == {"corporate_action_boundary"}
    assert all(f["severity"] == "warning" for f in audit_actions(raw))


def test_invalid_prices_and_missing_session():
    p = prices()
    assert "price_sessions" in codes(audit_prices(p.drop(p.index[2])))
    p.iloc[0, 0], p.iloc[1, 1] = 0, np.inf
    assert sum(f["code"] == "invalid_price" for f in audit_prices(p)) == 2


def cohort():
    p = prices()
    origins = pd.to_datetime(["2022-04-11", "2022-04-12"])
    ex = pd.DataFrame({"ticker": ["T", "HON"], "origin": origins, "split": ["train", "train"],
                       "latest_avail": pd.to_datetime(["2022-04-11 12:00Z", "2022-04-12 12:00Z"]),
                       "close": pd.DatetimeIndex(cal.closes.loc[origins]), "content": ["a", "b"],
                       "donor_1000": [-1, 0], "has_donor": [False, True], "candidates": [0, 1]})
    cfg = {"context_len": 5, "horizons": [2], "donor_days": 90,
           "donor_seed": 1000, "swap_seeds": [],
           "splits": {"train": ["2022-03-01", "2022-04-29"], "val": ["2022-05-02", "2022-05-31"]}}
    return ex, p, cfg


def test_future_donor_and_tampered_close_fail():
    ex, p, cfg = cohort()
    assert audit_cohort(ex, p, cfg) == []
    ex.loc[0, "donor_1000"] = 1
    assert "invalid_donor" in codes(audit_cohort(ex, p, cfg))
    ex.loc[0, "close"] += pd.Timedelta(days=1)
    assert "cohort_close" in codes(audit_cohort(ex, p, cfg))


def test_label_boundary_is_checked_even_if_origin_is_in_train():
    ex, p, cfg = cohort()
    cfg["splits"]["train"][1] = "2022-04-12"
    cfg["splits"]["val"][0] = "2022-04-13"
    assert "cohort_windows" in codes(audit_cohort(ex, p, cfg))


def test_donor_sentinel_counts_and_missing_draws_cannot_pass():
    ex, p, cfg = cohort()
    ex.loc[1, "donor_1000"] = -1
    assert "invalid_donor" in codes(audit_cohort(ex, p, cfg))
    assert "missing_donor_columns" in codes(audit_cohort(ex.drop(columns="donor_1000"), p, cfg))
    ex.loc[1, "has_donor"], ex.loc[1, "candidates"] = False, 0
    assert {"has_donor", "candidate_count"} <= codes(audit_cohort(ex, p, cfg))


def test_cli_writes_report_nonzero_on_leak_without_changing_input(tmp_path):
    source, output = tmp_path / "events.parquet", tmp_path / "audit.json"
    events(origin="2022-04-11").to_parquet(source)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_data.py"
    result = subprocess.run([sys.executable, str(script), "--events", str(source), "--out", str(output)], capture_output=True)
    assert result.returncode == 1, result.stderr.decode()
    report = json.loads(output.read_text())
    assert report["errors"] == 1
    assert report["inputs"]["events"]["sha256"] == before == hashlib.sha256(source.read_bytes()).hexdigest()
    refused = subprocess.run([sys.executable, str(script), "--events", str(source), "--out", str(source)], capture_output=True)
    assert refused.returncode == 2
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_sec_index_overrides_wrong_json_metadata_and_next_day_floor(tmp_path):
    accession = "0001193125-22-101751"
    folder = tmp_path / accession
    folder.mkdir()
    (folder / "index.htm").write_text('<div>Accepted</div><div class="info">2022-04-11 18:00:00</div>'
                                     '<div>Filing Date</div><div class="info">2022-04-12</div>')
    ev = events().assign(accession=accession)
    ev["accepted_at"] = ev.available_at
    assert codes(audit_sec_indexes(ev, tmp_path)) == {"sec_acceptance_mismatch", "available_before_sec_publication"}
    ev["accepted_at"] = pd.DatetimeIndex(["2022-04-11 18:00"], tz="America/New_York")
    ev["available_at"] = pd.DatetimeIndex(["2022-04-12 06:00"], tz="America/New_York")
    assert audit_sec_indexes(ev, tmp_path) == []
    (folder / "index.htm").unlink()
    assert codes(audit_sec_indexes(ev, tmp_path)) == {"missing_sec_index"}
    assert "missing_accession" in codes(audit_sec_indexes(ev.assign(accession=None), tmp_path))
