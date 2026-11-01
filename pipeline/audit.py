"""Read-only checks on source data, before loaders deduplicate or drop rows.

Warnings flag records for investigation; a large return or a corporate action is
not by itself proof of leakage. This module never repairs or rewrites prices.
"""

import re

import numpy as np
import pandas as pd

from pipeline.events import aware_times, cal, first_origin


def issue(code, detail, severity="error", **where):
    return {"code": code, "severity": severity, "detail": detail, **where}


def audit_events(events):
    findings = []
    required = {"ticker", "event_id", "available_at"}
    missing = sorted(required - set(events))
    if missing:
        return [issue("event_schema", f"Missing columns: {missing}")]
    if events.empty:
        return [issue("empty_events", "No event rows were audited", "warning")]
    if events[["ticker", "event_id"]].isna().any().any():
        findings.append(issue("missing_event_identity", "Null ticker or event_id"))
    for event_id, group in events[events.event_id.duplicated(False)].groupby("event_id"):
        conflict = len(group.drop_duplicates()) > 1
        findings.append(issue("conflicting_event_id" if conflict else "duplicate_event_id",
                              f"{len(group)} rows share this ID",
                              "error" if conflict else "warning", event_id=str(event_id)))
    try:
        available = aware_times(events.available_at, "available_at")
    except (TypeError, ValueError) as exc:
        return findings + [issue("invalid_available_at", str(exc))]
    if "accepted_at" in events:
        try:
            accepted = aware_times(events.accepted_at, "accepted_at")
            for i in np.flatnonzero(available < accepted):
                findings.append(issue("available_before_accepted", "Event predates SEC acceptance",
                                      event_id=str(events.iloc[i].event_id)))
        except (TypeError, ValueError) as exc:
            findings.append(issue("invalid_accepted_at", str(exc)))
    expected = pd.DatetimeIndex(first_origin(available))
    outside = (available < cal.first_session.tz_localize("UTC")) | expected.isna()
    for i in np.flatnonzero(outside):
        findings.append(issue("event_outside_calendar", "Availability is outside the supported calendar",
                              event_id=str(events.iloc[i].event_id)))
    if "origin" in events:
        try:
            origins = pd.DatetimeIndex(events.origin)
            if origins.tz is not None:
                raise ValueError("origin must be a timezone-naive session date")
            positions = cal.sessions.get_indexer(origins)
            for i, pos in enumerate(positions):
                where = {"event_id": str(events.iloc[i].event_id)}
                if pos < 0:
                    findings.append(issue("invalid_origin", "Origin is not an NYSE session", **where))
                elif available[i] > cal.closes.iloc[pos]:
                    findings.append(issue("event_after_origin_close", "Text is unavailable at the origin close",
                                          expected_origin=str(expected[i].date()), **where))
                elif not outside[i] and origins[i] != expected[i]:
                    findings.append(issue("delayed_origin", "Origin is later than the first eligible close",
                                          "warning", expected_origin=str(expected[i].date()), **where))
        except (TypeError, ValueError) as exc:
            findings.append(issue("invalid_origin", str(exc)))
    return findings


def audit_prices(closes, jump_threshold=0.30):
    if not 0 < jump_threshold < 1:
        raise ValueError("jump_threshold must be between 0 and 1")
    if closes.empty:
        return [issue("empty_prices", "No prices were audited")]
    idx = pd.DatetimeIndex(closes.index)
    if idx.tz is not None or not idx.is_unique or not idx.is_monotonic_increasing:
        return [issue("price_index", "Price index must be unique, increasing, timezone-naive session dates")]
    if not closes.columns.is_unique:
        return [issue("price_tickers", "Duplicate ticker columns")]
    try:
        expected = cal.sessions_in_range(idx.min(), idx.max())
    except ValueError as exc:
        return [issue("price_calendar", str(exc))]
    if not idx.equals(expected):
        return [issue("price_sessions", "Price index must include every NYSE session, with no off-session rows")]
    values = closes.to_numpy(float)
    findings = []
    invalid = np.isinf(values) | (values <= 0)
    for row, col in zip(*np.where(invalid)):
        findings.append(issue("invalid_price", "Non-finite or non-positive price",
                              ticker=str(closes.columns[col]), date=str(idx[row].date())))
    missing = int(np.isnan(values).sum())
    if missing:
        findings.append(issue("missing_prices", f"{missing} missing prices; affected windows must be excluded", "warning"))
    # Never bridge a missing session or forward fill when measuring a jump.
    returns = closes.pct_change(fill_method=None).to_numpy(float)
    for row, col in zip(*np.where(np.isfinite(returns) & (np.abs(returns) >= jump_threshold))):
        findings.append(issue("large_price_move", "Review raw prices and corporate actions; not proof of leakage",
                              "warning", ticker=str(closes.columns[col]), date=str(idx[row].date()),
                              return_fraction=float(returns[row, col])))
    return findings


def audit_actions(raw):
    """Inspect the fetch_prices raw schema; adjusted prices can hide action jumps."""
    missing = sorted({"date", "ticker", "splits"} - set(raw))
    if missing:
        return [issue("raw_price_schema", f"Missing columns: {missing}")]
    findings = []
    if raw.duplicated(["date", "ticker"]).any():
        findings.append(issue("duplicate_raw_price", "Multiple raw prices for one ticker/session"))
    for row in raw[raw.splits.notna() & (raw.splits != 0) & (raw.splits != 1)].itertuples():
        findings.append(issue("corporate_action_boundary",
                              "Vendor action flag: verify split/distribution treatment in contexts and labels; "
                              "adjusted-price continuity alone cannot clear this case",
                              "warning", ticker=str(row.ticker), date=str(pd.Timestamp(row.date).date())))
    return findings


def audit_sec_indexes(events, raw_dir):
    """Compare event metadata to the cached EDGAR index, without network access."""
    required = {"accession", "available_at", "accepted_at"}
    if missing := sorted(required - set(events)):
        return [issue("sec_schema", f"Missing columns: {missing}")]
    findings = []
    if events.accession.isna().any():
        findings.append(issue("missing_accession", "Null accession prevents SEC source verification"))
    for accession, group in events.groupby("accession"):
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", str(accession)):
            findings.append(issue("invalid_accession", "Invalid SEC accession", accession=str(accession)))
            continue
        paths = [raw_dir / accession / name for name in ["index.htm", "index.html"]]
        path = next((p for p in paths if p.is_file()), None)
        if path is None:
            findings.append(issue("missing_sec_index", "SEC source timestamp was not independently checked",
                                  "warning", accession=accession))
            continue
        html = path.read_text(errors="replace")
        try:
            def field(label):
                match = re.search(rf'{label}</div>\s*<div class="info">([^<]+)<', html)
                if match is None:
                    raise ValueError(f"Missing {label} in SEC index")
                return match.group(1).strip()
            accepted = pd.Timestamp(field("Accepted"), tz="America/New_York").tz_convert("UTC")
            dated = pd.Timestamp(field("Filing Date"), tz="America/New_York") + pd.Timedelta(hours=6)
            earliest = max(accepted, dated.tz_convert("UTC"))
            recorded = aware_times(group.accepted_at, "accepted_at")
            available = aware_times(group.available_at, "available_at")
            if (recorded != accepted).any():
                findings.append(issue("sec_acceptance_mismatch", "accepted_at differs from the SEC index",
                                      accession=accession, expected_accepted_at=accepted.isoformat()))
            if (available < earliest).any():
                findings.append(issue("available_before_sec_publication", "available_at precedes the SEC availability rule",
                                      accession=accession, expected_available_at=earliest.isoformat()))
            if (available > earliest).any():
                findings.append(issue("conservative_availability", "available_at is later than the SEC availability rule",
                                      "warning", accession=accession))
        except (TypeError, ValueError) as exc:
            findings.append(issue("invalid_sec_index", str(exc), accession=accession))
    return findings


def audit_cohort(examples, closes, config):
    """Check exported cohort splits, price windows and all stored donor draws."""
    from pipeline.earnings import assign_splits, check_label_gaps, donor_candidates, price_windows

    findings = []
    required = {"ticker", "origin", "split", "latest_avail", "close", "content", "candidates", "has_donor"}
    missing = sorted(required - set(examples))
    if missing:
        return [issue("cohort_schema", f"Missing columns: {missing}")]
    if examples.empty:
        return [issue("empty_cohort", "No cohort rows were audited", "warning")]
    events = examples.assign(event_id=np.arange(len(examples)).astype(str), available_at=examples.latest_avail)
    findings.extend(audit_events(events[["ticker", "event_id", "origin", "available_at"]]))
    expected = assign_splits(examples.origin, config["splits"])
    if ((expected == "") | (expected != examples.split.to_numpy())).any():
        findings.append(issue("cohort_split", "Examples disagree with configured split bounds"))
    horizon = max(config["horizons"])
    try:
        _, _, valid = price_windows(closes, examples.ticker, examples.origin, config["context_len"], horizon)
        if not valid.all():
            findings.append(issue("cohort_prices", f"{int((~valid).sum())} incomplete/non-positive price windows"))
        check_label_gaps(closes.index, examples.origin, examples.split.to_numpy(), config["splits"], horizon)
    except (ValueError, IndexError) as exc:
        findings.append(issue("cohort_windows", str(exc)))
    try:
        actual_closes = pd.DatetimeIndex(cal.closes.loc[pd.DatetimeIndex(examples.origin)])
        if not aware_times(examples.close, "close").equals(actual_closes):
            findings.append(issue("cohort_close", "Stored close disagrees with NYSE close"))
            return findings  # untrusted closes cannot establish donor causality
        candidates = donor_candidates(examples, config["donor_days"])
        counts = np.array([len(c) for c in candidates])
        if (examples.candidates.to_numpy() != counts).any():
            findings.append(issue("candidate_count", "Stored donor counts disagree with recomputed eligible donors"))
        if (examples.has_donor.to_numpy() != (counts > 0)).any():
            findings.append(issue("has_donor", "Stored eligibility disagrees with recomputed donor availability"))
        seeds = [config["donor_seed"]] + config["swap_seeds"]
        missing = sorted({f"donor_{s}" for s in seeds} - set(examples))
        if missing:
            findings.append(issue("missing_donor_columns", f"Missing configured donor draws: {missing}"))
        for column in examples.filter(regex=r"^donor_\d+$"):
            for i, donor in enumerate(examples[column]):
                if (pd.isna(donor) or not np.isfinite(donor) or donor != int(donor)
                        or (donor != -1 if counts[i] == 0 else donor not in candidates[i])):
                    findings.append(issue("invalid_donor", "Donor violates time, split, ticker or content constraints",
                                          row=i, column=column))
    except (TypeError, ValueError, KeyError) as exc:
        findings.append(issue("cohort_donors", str(exc)))
    return findings
