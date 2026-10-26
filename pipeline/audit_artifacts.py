"""Cross-check exported cohort artifacts without running any model."""

import numpy as np
import pandas as pd

from pipeline.audit import issue
from pipeline.earnings import aggregate, metadata, price_windows


def audit_action_windows(examples, closes, raw, config):
    """Enumerate action boundaries crossed within contexts or origin-relative labels.

    An action on the first context observation does not cross two observations
    inside that context. An action at the origin can cross the context but not
    the forward return label; an action at the final target date does cross it.
    """
    missing = sorted({"ticker", "origin"} - set(examples))
    raw_missing = sorted({"ticker", "date", "splits"} - set(raw))
    if missing or raw_missing:
        return [issue("action_window_schema", f"Missing cohort columns {missing}; raw-price columns {raw_missing}")]
    idx = pd.DatetimeIndex(closes.index)
    if not idx.is_unique or not idx.is_monotonic_increasing or idx.tz is not None:
        return [issue("action_window_index", "Price index must be unique, sorted, timezone-naive sessions")]
    try:
        origins = pd.DatetimeIndex(examples.origin)
        action_dates = pd.DatetimeIndex(raw.date)
        if origins.tz is not None or action_dates.tz is not None or action_dates.isna().any():
            raise ValueError("Origins and action dates must be non-null timezone-naive session dates")
        positions = idx.get_indexer(origins)
        length, horizons = int(config["context_len"]), sorted(set(config["horizons"]))
        if length < 1 or not horizons or any(not isinstance(h, int) or h < 1 for h in horizons):
            raise ValueError("Context and horizons must be positive session counts")
    except (TypeError, ValueError, KeyError) as exc:
        return [issue("action_window_schema", str(exc))]
    findings = []
    invalid = (positions < length - 1) | (positions + max(horizons) >= len(idx))
    if invalid.any():
        findings.append(issue("action_window_bounds", "Some cohort rows lack complete context/target sessions",
                              rows=np.flatnonzero(invalid).tolist()))
    actions = raw.loc[raw.splits.notna() & (raw.splits != 0) & (raw.splits != 1), ["ticker", "date"]].drop_duplicates()
    for action in actions.itertuples(index=False):
        date = pd.Timestamp(action.date)
        if date not in idx:
            # A wider raw-price history may legitimately contain earlier/later actions.
            if idx.empty or date < idx[0] or date > idx[-1]:
                continue
            findings.append(issue("action_not_session", "Action inside price history is absent from its session index",
                                  ticker=str(action.ticker), date=str(date.date())))
            continue
        action_pos = idx.get_loc(date)
        relevant = (examples.ticker.to_numpy() == action.ticker) & ~invalid
        for row in np.flatnonzero(relevant):
            origin_pos = positions[row]
            start = origin_pos - length + 1
            context = start < action_pos <= origin_pos
            labels = [int(h) for h in horizons if origin_pos < action_pos <= origin_pos + h]
            if context or labels:
                findings.append(issue("corporate_action_window", "Review split/distribution accounting for this forecast window",
                                      "warning", row=int(row), ticker=str(action.ticker),
                                      origin=str(origins[row].date()), action_date=str(date.date()),
                                      context_start=str(idx[start].date()), crosses_context=bool(context),
                                      label_horizons=labels,
                                      has_donor=bool(examples.iloc[row].has_donor) if "has_donor" in examples else None))
    return findings


def _compare_array(name, actual, expected, findings, *, rtol=0, atol=0):
    if actual.shape != expected.shape:
        findings.append(issue("array_shape", "Saved array shape differs from reconstructed source",
                              array=name, expected=list(expected.shape), actual=list(actual.shape)))
        return
    same = np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)
    bad = ~same.reshape(len(expected), -1).all(axis=1) if len(expected) else np.zeros(0, bool)
    if bad.any():
        findings.append(issue("array_source_mismatch", "Saved array differs from reconstructed source in cohort row order",
                              array=name, rows=np.flatnonzero(bad).tolist()))


def _filing_reference(examples, filings, embeddings, findings):
    required = {"ticker", "origin", "available_at", "accession", "source", "ntok", "sha"}
    if missing := sorted(required - set(filings)):
        findings.append(issue("filing_schema", f"Missing source filing columns: {missing}"))
        return None
    usable = filings[filings.source != "missing"].copy()
    if usable.empty:
        findings.append(issue("missing_source_filings", "No usable source filings for the cohort"))
        return None
    if usable[["ticker", "origin", "available_at", "accession", "source", "sha"]].isna().any().any():
        findings.append(issue("invalid_source_filings", "Null filing identity, timestamp or source"))
        return None
    if usable.duplicated(["ticker", "accession"]).any():
        findings.append(issue("duplicate_source_filing", "Duplicate ticker/accession in usable filings"))
        return None
    if examples.duplicated(["ticker", "origin"]).any():
        findings.append(issue("duplicate_cohort_row", "Multiple cohort rows have the same ticker/origin"))
        return None
    keys = sorted(set(usable.sha))
    usable["row"] = pd.Index(keys).get_indexer(usable.sha)
    usable["exhibit"] = usable.source == "exhibit"
    try:
        source, groups = aggregate(usable)
        lookup = pd.MultiIndex.from_frame(source[["ticker", "origin"]])
        positions = lookup.get_indexer(pd.MultiIndex.from_frame(examples[["ticker", "origin"]]))
        if (positions < 0).any():
            findings.append(issue("missing_source_example", "Cohort row has no matching usable source filings",
                                  rows=np.flatnonzero(positions < 0).tolist()))
            return None
        reference = source.iloc[positions].reset_index(drop=True)
        fields = ["n", "first_avail", "latest_avail", "exhibit", "tokens", "accessions", "shas", "close", "minutes", "id", "content"]
        for field in fields:
            if field not in examples:
                findings.append(issue("cohort_source_schema", "Missing field needed to verify source aggregation", column=field))
                continue
            left, right = examples[field].reset_index(drop=True), reference[field]
            if pd.api.types.is_numeric_dtype(right):
                same = np.isclose(left.to_numpy(float), right.to_numpy(float), rtol=1e-12, atol=1e-12)
            else:
                same = (left == right).fillna(False).to_numpy(bool)
            if not same.all():
                findings.append(issue("cohort_source_mismatch", "Cohort metadata differs from source filing aggregation",
                                      column=field, rows=np.flatnonzero(~same).tolist()))
        if embeddings is None:
            return None
        if missing := sorted({"sha", "x", "ntok"} - set(embeddings)):
            findings.append(issue("embedding_schema", f"Missing embedding-cache arrays: {missing}"))
            return None
        shas, x, tokens = np.asarray(embeddings["sha"]), np.asarray(embeddings["x"]), np.asarray(embeddings["ntok"])
        if shas.ndim != 1 or x.ndim != 2 or tokens.ndim != 1 or len(shas) != len(x) or len(tokens) != len(x) or x.shape[1] == 0:
            findings.append(issue("embedding_shape", "Embedding SHA, vector and token arrays do not align"))
            return None
        if not pd.Index(shas).is_unique or pd.isna(shas).any() or not np.isfinite(x).all() or not np.isfinite(tokens).all():
            findings.append(issue("invalid_embedding_cache", "Embedding keys must be unique; values and token counts finite"))
            return None
        locations = pd.Index(shas).get_indexer(keys)
        if (locations < 0).any():
            findings.append(issue("missing_embedding", "Source filing hashes are absent from the supplied embedding cache",
                                  shas=np.asarray(keys)[locations < 0].tolist()))
            return None
        filing_tokens = tokens[pd.Index(shas).get_indexer(usable.sha)]
        if not np.array_equal(filing_tokens, usable.ntok.to_numpy()):
            findings.append(issue("filing_tokens_mismatch", "Source filing token counts differ from the embedding cache"))
        vectors = x[locations]
        # Same mean-then-unit-normalize pooling as encoders.transforms.pool,
        # without importing the model/encoder registry.
        pooled = np.stack([vectors[groups[i]].mean(axis=0) for i in positions])
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if (norms == 0).any() or not np.isfinite(norms).all():
            findings.append(issue("invalid_pooled_embedding", "Source embeddings yield a zero/non-finite pooled vector"))
            return None
        return (pooled / norms).astype(np.float32)
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        findings.append(issue("source_reconstruction", str(exc)))
        return None


def audit_arrays(examples, closes, arrays, config, *, filings=None, embeddings=None):
    """Verify arrays.npz in complete pre-donor-filter cohort order."""
    findings = []
    if missing := sorted({"ticker", "origin"} - set(examples)):
        return [issue("array_cohort_schema", f"Missing cohort identity columns: {missing}")]
    required = {"context", "target", "u", "z"}
    if missing := sorted(required - set(arrays)):
        findings.append(issue("array_schema", f"Missing serialized arrays: {missing}"))
    loaded = {}
    for name in required & set(arrays):
        try:
            value = np.asarray(arrays[name])
            expected_dtype = np.dtype("float64" if name == "u" else "float32")
            if value.dtype != expected_dtype:
                findings.append(issue("array_dtype", "Serialized dtype differs from cohort writer contract", array=name,
                                      expected=str(expected_dtype), actual=str(value.dtype)))
            if value.ndim != 2 or value.shape[0] != len(examples) or value.shape[1] == 0:
                findings.append(issue("array_shape", "Array must be a nonempty-width matrix with one row per cohort example",
                                      array=name, actual=list(value.shape), expected_rows=len(examples)))
                continue
            if value.dtype.kind != "f" or not np.isfinite(value).all():
                findings.append(issue("invalid_array", "Array must contain only finite floating-point values", array=name))
                continue
            loaded[name] = value
        except (TypeError, ValueError) as exc:
            findings.append(issue("invalid_array", str(exc), array=name))
    try:
        context, target, valid = price_windows(closes, examples.ticker, examples.origin,
                                               config["context_len"], max(config["horizons"]))
        if not valid.all():
            findings.append(issue("array_price_source", "Cannot validate tensors against incomplete/non-positive source windows",
                                  rows=np.flatnonzero(~valid).tolist()))
        else:
            for name, expected in [("context", context), ("target", target)]:
                if name in loaded:
                    _compare_array(name, loaded[name], expected, findings)
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        findings.append(issue("array_price_source", str(exc)))
    try:
        fields = examples[["n", "minutes", "exhibit", "tokens"]].to_numpy(float)
        invalid = (~np.isfinite(fields).all() or (fields[:, 0] < 1).any() or (fields[:, 1:] < 0).any()
                   or (fields[:, 2] > 1).any())
        if invalid:
            raise ValueError("Invalid count, minutes, exhibit share or tokens in cohort metadata")
        if "u" in loaded:
            _compare_array("u", loaded["u"], metadata(examples), findings, rtol=1e-12, atol=1e-12)
    except (TypeError, ValueError, KeyError) as exc:
        findings.append(issue("array_metadata_source", str(exc)))
    if "z" in loaded and not np.allclose(np.linalg.norm(loaded["z"], axis=1), 1, rtol=1e-5, atol=1e-5):
        findings.append(issue("embedding_norm", "Pooled embeddings must have unit norm", array="z"))
    if filings is None or embeddings is None:
        findings.append(issue("embedding_provenance_unchecked", "Provide both source filings and embedding cache to verify saved z values", "warning"))
    if filings is not None:
        expected_z = _filing_reference(examples, filings, embeddings, findings)
        if expected_z is not None and "z" in loaded:
            _compare_array("z", loaded["z"], expected_z, findings, rtol=1e-6, atol=1e-7)
    return findings
