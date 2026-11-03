import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from surprise import textdata
from surprise.textdata import COLS, copy_raw, load_emb, reinit, save_emb, text_table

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
