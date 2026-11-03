import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from surprise import textdata
from surprise.textdata import COLS, available_at, cap_suffix, copy_raw, dedupe_accessions, embed_new, load_emb, partial_events, reinit, save_emb, text_table, universe_paths

BODY = "Quarterly release with revenue and earnings for the period."
INDEX = ('<table summary="Document Format Files"><tr><th>h</th></tr>'
         '<tr><td>1</td><td>d</td><td><a href="/p.htm">p</a></td><td>8-K</td><td>1</td></tr>'
         '<tr><td>2</td><td>d</td><td><a href="/ex.htm">e</a></td><td>EX-99.1</td><td>1</td></tr></table>')
PRIMARY = "<p>Item 2.02. Results of Operations and Financial Condition. The release is attached as Exhibit 99.1.</p>"


def make_filing(raw, acc, exhibit=True):
    d = raw / acc
    d.mkdir(parents=True)
    (d / "index.htm").write_text(INDEX)
    (d / "p.htm").write_text(PRIMARY)
    if exhibit:
        (d / "ex.htm").write_text(f"<p>{BODY}</p>")


def events(accs):
    return pd.DataFrame({"ticker": "AAA", "accession": accs, "cik": 1, "available_at": pd.Timestamp("2024-05-01 21:00", tz="UTC"),
                         "filing_date": "2024-05-01", "items": "2.02,9.01", "url": [f"https://www.sec.gov/x/{a}/p.htm" for a in accs]})


def test_copy_raw_matches_sha256(tmp_path):
    make_filing(tmp_path / "src_root", "a1")
    src = tmp_path / "src_root" / "a1"
    log = copy_raw(src, tmp_path / "dst")
    assert set(log) == {"index.htm", "p.htm", "ex.htm"}
    for name, h in log.items():
        assert hashlib.sha256((tmp_path / "dst" / name).read_bytes()).hexdigest() == h
    assert not (tmp_path / "dst.part").exists()


def test_copy_raw_refuses_mismatch(tmp_path, monkeypatch):
    make_filing(tmp_path / "src_root", "a1")

    def bad(a, b):
        b.write_bytes(a.read_bytes() + b"x")

    monkeypatch.setattr(textdata.shutil, "copyfile", bad)
    with pytest.raises(ValueError, match="mismatch"):
        copy_raw(tmp_path / "src_root" / "a1", tmp_path / "dst")
    assert not (tmp_path / "dst").exists()


def test_text_table_one_row_per_accession(tmp_path):
    raw = tmp_path / "raw"
    make_filing(raw, "a1")
    make_filing(raw, "a2", exhibit=False)
    df, bodies, n = text_table(events(["a1", "a2"]), raw, None, 20)
    assert list(df.columns) == COLS
    assert df["accession"].tolist() == ["a1", "a2"]
    assert df["source"].tolist() == ["exhibit", "primary"]
    assert df["text_reason"].tolist() == ["original_exhibit", "missing_exhibit"]
    assert df.loc[0, "sha"] == hashlib.sha256(BODY.encode()).hexdigest()
    assert df.loc[0, "exhibit_sha256"] == hashlib.sha256(f"<p>{BODY}</p>".encode()).hexdigest()
    assert df["available_ts"].dtype == "datetime64[ns, UTC]"
    assert df["filing_date"].dtype == "datetime64[ns]"
    assert bodies[df.loc[0, "sha"]] == BODY
    assert n == 0


def test_text_table_fetches_missing_exhibit(tmp_path):
    raw = tmp_path / "raw"
    make_filing(raw, "a1", exhibit=False)
    calls = []

    def fetch(url, path):
        calls.append(url)
        path.write_text(f"<p>{BODY}</p>")
        return True

    df, _, n = text_table(events(["a1"]), raw, fetch, 20)
    assert calls == ["https://www.sec.gov/ex.htm"]
    assert n == 1
    assert df.loc[0, "source"] == "exhibit"


def test_missing_source_when_nothing_long_enough(tmp_path):
    raw = tmp_path / "raw"
    make_filing(raw, "a1", exhibit=False)
    df, _, _ = text_table(events(["a1"]), raw, None, 5000)
    assert df.loc[0, "source"] == "missing"
    assert df.loc[0, "exhibit_sha256"] is None


def test_emb_round_trip(tmp_path):
    acc = ["z9", "a1", "m5"]
    x = np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)
    save_emb(tmp_path / "e.npz", pd.Series(acc), x, [10, 20, 30], [1, 2, 3])
    z = load_emb(tmp_path / "e.npz")
    assert z["accession"].tolist() == acc
    assert np.array_equal(z["x"], x) and z["x"].dtype == np.float32
    assert z["ntok"].tolist() == [10, 20, 30]
    assert z["nchunks"].tolist() == [1, 2, 3]


def tiny():
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))


def init(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.normal_(m.weight)
        torch.nn.init.zeros_(m.bias)


def test_reinit_is_deterministic_under_seed():
    a, b, c = (reinit(tiny(), init, s) for s in (0, 0, 1))
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)
    assert not torch.equal(a[0].weight, c[0].weight)


def test_reinit_clears_loaded_flags():
    m = tiny()
    for p in m.parameters():
        p._is_hf_initialized = True
    reinit(m, init, 0)
    assert not any(p._is_hf_initialized for p in m.parameters())


def test_universe_paths():
    root = Path("r")
    assert universe_paths(root, "core") == (root / "data/events/events.parquet", root / "data/events/raw/filings", root / "data/text/core")
    assert universe_paths(root, "sp500") == (root / "data/events/extension/events.parquet", root / "data/events/extension/raw/filings", root / "data/text/sp500")


def test_available_at_after_1730_waits_for_next_filing_day_0600():
    assert available_at("2024-05-01 18:10:00", "2024-05-02") == datetime(2024, 5, 2, 10, 0, tzinfo=timezone.utc)
    assert available_at("2024-05-01 16:05:00", "2024-05-01") == datetime(2024, 5, 1, 20, 5, tzinfo=timezone.utc)
    assert available_at("2024-01-10 04:00:00", "2024-01-10") == datetime(2024, 1, 10, 11, 0, tzinfo=timezone.utc)


def index_page(cik, accepted, filed, items, primary):
    rows = f'<tr><td>1</td><td>d</td><td><a href="/Archives/edgar/data/{cik}/{primary}">{primary}</a></td><td>8-K</td><td>1</td></tr>'
    return ('<span class="companyName">Co (Filer)<acronym>CIK</acronym>: '
            f'<a href="/cgi-bin/browse-edgar?CIK={cik:010d}&amp;action=getcompany">{cik:010d}</a></span>'
            f'<div class="infoHead">Filing Date</div><div class="info">{filed}</div><div class="infoHead">Accepted</div><div class="info">{accepted}</div>'
            f'<div class="infoHead">Items</div><div class="info">{items}</div>'
            f'<table summary="Document Format Files"><tr><th>h</th></tr>{rows}</table>')


def test_partial_events_toy_folder(tmp_path):
    raw = tmp_path / "raw"
    ok, nodoc, noidx, other = (raw / a for a in ("0000000007-24-000001", "0000000007-24-000002", "0000000007-24-000003", "0000000099-24-000004"))
    for d in (ok, nodoc, noidx, other):
        d.mkdir(parents=True)
    ok.joinpath("index.htm").write_text(index_page(7, "2024-05-01 18:10:00", "2024-05-02", "Item 2.02: Results<br />Item 9.01: Exhibits<br />", "p.htm"))
    ok.joinpath("p.htm").write_text(PRIMARY)
    nodoc.joinpath("index.htm").write_text(index_page(7, "2024-05-01 10:00:00", "2024-05-01", "Item 2.02: Results<br />", "q.htm"))
    other.joinpath("index.htm").write_text(index_page(99, "2024-05-01 10:00:00", "2024-05-01", "Item 2.02: Results<br />", "r.htm"))
    other.joinpath("r.htm").write_text(PRIMARY)
    ev, info = partial_events(raw, {"AAA": [7]})
    assert info == {"folders": 4, "used": 1, "skipped_no_index": 1, "skipped_no_primary": 1, "skipped_unknown_cik": 1}
    r = ev.iloc[0]
    assert len(ev) == 1 and r.ticker == "AAA" and r.accession == ok.name and r.cik == 7
    assert r.available_at == pd.Timestamp("2024-05-02 10:00", tz="UTC")
    assert r.filing_date == "2024-05-02" and r["items"] == "2.02,9.01" and r.event_type == "8-K"
    assert r.url == "https://www.sec.gov/Archives/edgar/data/7/p.htm"
    ok.joinpath("index.htm").write_text(index_page(7, "2024-05-01 18:10:00", "2024-05-02", "Item 2.02", "p.htm").replace("</table>", '<tr><td>2</td><td>d</td><td><a href="/ex.htm">e</a></td><td>EX-99.1</td><td>1</td></tr></table>'))
    ok.joinpath("ex.htm").write_text(f"<p>{BODY}</p>")
    df, _, _ = text_table(partial_events(raw, {"AAA": [7]})[0], raw, None, 20)
    assert df.loc[0, "source"] == "exhibit" and df.loc[0, "available_ts"] == pd.Timestamp("2024-05-02 10:00", tz="UTC")


def test_dedupe_prefers_universe_ticker_then_first():
    ev = pd.DataFrame({"ticker": ["GOOG", "GOOGL", "FOX", "FOXA", "NWS", "NWSA", "AAA"], "accession": ["a", "a", "b", "b", "c", "c", "d"]})
    out, dropped = dedupe_accessions(ev, ["GOOGL", "AAA"])
    assert out["ticker"].tolist() == ["GOOGL", "FOX", "NWS", "AAA"]
    assert dropped == ["FOXA", "GOOG", "NWSA"]


class Stub:
    def encode(self, texts):
        n = np.array([len(t) for t in texts])
        x = np.stack([np.full(3, float(len(t))) for t in texts]).astype(np.float32)
        return x, n, np.ones(len(texts), dtype=int)


def toy_table(accs, texts):
    return pd.DataFrame({"accession": accs, "sha": [hashlib.sha256(t.encode()).hexdigest() for t in texts]}), {hashlib.sha256(t.encode()).hexdigest(): t for t in texts}


def test_cap_suffix_names_outputs():
    assert cap_suffix(16000) == "_c16k"
    assert cap_suffix(None) == ""


def test_embed_new_truncates_to_max_chars(tmp_path):
    ok, bodies = toy_table(["a1"], ["x" * 50])
    embed_new(tmp_path / "e.npz", ok, bodies, Stub, 20)
    z = load_emb(tmp_path / "e.npz")
    assert z["ntok"].tolist() == [20]


def test_embed_new_appends_only_missing(tmp_path):
    path = tmp_path / "e.npz"
    ok, bodies = toy_table(["a1", "a2"], ["x" * 5, "y" * 7])
    embed_new(path, ok, bodies, Stub)
    calls = []

    def stub():
        calls.append(1)
        return Stub()

    assert embed_new(path, ok, bodies, stub) is None
    assert calls == []
    ok, bodies = toy_table(["a3", "a1", "a2"], ["z" * 9, "x" * 5, "y" * 7])
    n, c = embed_new(path, ok, bodies, stub)
    z = load_emb(path)
    assert n.tolist() == [9] and calls == [1]
    assert z["accession"].tolist() == ["a1", "a2", "a3"]
    assert z["ntok"].tolist() == [5, 7, 9]
    assert z["x"][:, 0].tolist() == [5.0, 7.0, 9.0]


def test_text_table_jobs_match_serial_with_fetch(tmp_path):
    for r in ("r1", "r2"):
        for acc, ex in (("a1", True), ("a2", False), ("a3", True)):
            make_filing(tmp_path / r, acc, ex)

    def fetch(url, path):
        path.write_text(f"<p>{BODY} fetched</p>")
        return True

    ev = events(["a1", "a2", "a3"])
    one, b1, n1 = text_table(ev, tmp_path / "r1", fetch, 20)
    two, b2, n2 = text_table(ev, tmp_path / "r2", fetch, 20, 2)
    assert two.equals(one) and b1 == b2 and n1 == n2 == 1
