import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from surprise import harness as h
from surprise import text as tx
from surprise.candidate import DEFAULTS, MODELS, TEXT_MODELS

spec = importlib.util.spec_from_file_location("run_surprise", Path(__file__).resolve().parents[1] / "scripts" / "run_surprise.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

T0 = pd.Timestamp("2020-01-10 14:30", tz="UTC")
COUNTS = {"AAA": 10, "BBB": 4, "CCC": 3}
D = 20


def toy_docs():
    rows = []
    for t, k in COUNTS.items():
        for j in range(k):
            i = len(rows)
            rows.append(dict(accession=f"acc{i:02d}", ticker=t, available_ts=T0 + pd.Timedelta(days=30 * j + {"AAA": 0, "BBB": 7, "CCC": 11}[t]), chars=1000.0 + i, nchunks=1 + i % 3, source="exhibit" if i % 2 == 0 else "primary"))
    docs = pd.DataFrame(rows)
    docs["available_ts"] = pd.DatetimeIndex(docs["available_ts"]).as_unit("ns")
    emb = {"index": {a: i for i, a in enumerate(docs["accession"])}, "x": np.eye(len(docs), D, dtype=np.float32)}
    return docs, emb


def meta_at(rows):
    df = pd.DataFrame(rows, columns=["ticker", "origin_ts"])
    df["origin_ts"] = pd.DatetimeIndex(df["origin_ts"]).as_unit("ns")
    return df


def ids(x):
    return np.where(np.abs(x).sum(-1) > 0, x.argmax(-1), -1)


def test_slots_respect_availability_to_the_minute_and_right_align():
    docs, emb = toy_docs()
    aaa = docs[docs["ticker"] == "AAA"]["available_ts"].reset_index(drop=True)
    m = meta_at([("AAA", aaa[4]), ("AAA", aaa[4] - pd.Timedelta(minutes=1)), ("AAA", aaa[9] + pd.Timedelta(days=1)), ("AAA", aaa[0] - pd.Timedelta(days=1))])
    x, mask, tm = tx.text_block(m, docs, emb, "actual")
    assert x.shape == (4, 8, D) and x.dtype == np.float32 and mask.dtype == bool
    assert ids(x)[0].tolist() == [-1, -1, -1, 0, 1, 2, 3, 4]
    assert mask[0].tolist() == [False] * 3 + [True] * 5
    assert ids(x)[1].tolist() == [-1, -1, -1, -1, 0, 1, 2, 3]
    assert ids(x)[2].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]
    assert not mask[3].any()
    assert (x[~mask] == 0).all()
    assert tm["n_docs"].tolist() == [5, 4, 8, 0]
    assert tm["newest_doc_ts"].iloc[0] == aaa[4]
    assert tm["newest_doc_age_days"].iloc[2] == pytest.approx(1.0)
    assert np.isnan(tm["newest_doc_age_days"].iloc[3]) and pd.isna(tm["newest_doc_ts"].iloc[3])
    assert (tm["n_leak"] == 0).all()


def test_firms_are_matched_by_ticker_and_unknown_firm_is_empty():
    docs, emb = toy_docs()
    m = meta_at([("BBB", T0 + pd.Timedelta(days=100)), ("ZZZ", T0 + pd.Timedelta(days=100))])
    x, mask, _ = tx.text_block(m, docs, emb, "actual")
    assert ids(x)[0].tolist()[-4:] == [10, 11, 12, 13]
    assert not mask[1].any()


def test_previous_drops_the_newest_release():
    docs, emb = toy_docs()
    m = meta_at([("AAA", T0 + pd.Timedelta(days=95)), ("BBB", T0 + pd.Timedelta(days=8)), ("CCC", T0 + pd.Timedelta(days=12))])
    xa, ma, _ = tx.text_block(m, docs, emb, "actual")
    xp, mp, tp = tx.text_block(m, docs, emb, "previous")
    assert ids(xa)[0].tolist() == [-1, -1, -1, -1, 0, 1, 2, 3]
    assert ids(xp)[0].tolist() == [-1, -1, -1, -1, -1, 0, 1, 2]
    assert mp[1].sum() == 0 and ma[1].sum() == 1
    assert mp[2].sum() == 0 and ma[2].sum() == 1
    assert tp["n_docs"].tolist() == [3, 0, 0]


def test_one_keeps_a_single_slot():
    docs, emb = toy_docs()
    m = meta_at([("AAA", T0 + pd.Timedelta(days=95)), ("AAA", T0 - pd.Timedelta(days=1))])
    x, mask, tm = tx.text_block(m, docs, emb, "one")
    assert mask[0].tolist() == [False] * 7 + [True]
    assert ids(x)[0, 7] == 3
    assert not mask[1].any()
    assert tm["n_docs"].tolist() == [1, 0]
    assert (x[:, :7] == 0).all()


def test_donor_never_uses_own_text_and_respects_availability():
    docs, emb = toy_docs()
    own = docs.groupby("ticker")["accession"].apply(lambda s: set(emb["index"][a] for a in s)).to_dict()
    rows = [(t, T0 + pd.Timedelta(days=d)) for t in COUNTS for d in range(0, 300, 9)] + [("AAA", T0 - pd.Timedelta(days=5))]
    m = meta_at(rows)
    x, mask, tm = tx.text_block(m, docs, emb, "donor", seed=3)
    xa, ma, _ = tx.text_block(m, docs, emb, "actual")
    got = ids(x)
    for i, (t, o) in enumerate(rows):
        for s in range(8):
            if got[i, s] < 0:
                continue
            assert got[i, s] not in own[t]
            assert docs["available_ts"].iloc[got[i, s]] <= o
            row = docs[docs["ticker"] != t]
            newest = row[row["available_ts"] <= o]
            assert docs["available_ts"].iloc[got[i, s]] == newest.groupby("ticker")["available_ts"].max().get(docs["ticker"].iloc[got[i, s]])
    assert (mask <= ma).all()
    assert mask[:, 7].sum() > 0
    assert (tm["n_leak"] == 0).all()
    x2, mask2, _ = tx.text_block(m, docs, emb, "donor", seed=3)
    assert np.array_equal(x, x2)
    x3, _, _ = tx.text_block(m, docs, emb, "donor", seed=4)
    assert not np.array_equal(x, x3)


def test_donor_metadata_is_the_donors_own():
    docs, emb = toy_docs()
    m = meta_at([("AAA", T0 + pd.Timedelta(days=200))])
    x, mask, tm = tx.text_block(m, docs, emb, "donor")
    mb = tm.attrs["meta_block"]
    for s in range(8):
        d = ids(x)[0, s]
        if d < 0:
            assert not mask[0, s] and (mb[0, s] == 0).all()
            continue
        assert mb[0, s, 0] == pytest.approx(np.log(docs["chars"].iloc[d]))
        assert mb[0, s, 1] == pytest.approx(np.log(docs["nchunks"].iloc[d]))
        age = (m["origin_ts"].iloc[0] - docs["available_ts"].iloc[d]).total_seconds() / 86400 / 365
        assert mb[0, s, 4] == pytest.approx(age, abs=1e-5)


def test_shifted_needs_leak_ok_and_reports_leaking_slots():
    docs, emb = toy_docs()
    aaa = docs[docs["ticker"] == "AAA"]["available_ts"].reset_index(drop=True)
    m = meta_at([("AAA", aaa[4] + pd.Timedelta(days=1)), ("AAA", aaa[9] + pd.Timedelta(days=1))])
    with pytest.raises(ValueError):
        tx.text_block(m, docs, emb, "shifted")
    with pytest.raises(ValueError):
        tx.cached_block("unused.npz", m, "core", "bge", "shifted")
    x, mask, tm = tx.text_block(m, docs, emb, "shifted", leak_ok=True)
    assert ids(x)[0].tolist() == [-1, -1, -1, 0, 1, 2, 3, 5]
    assert tm["n_leak"].tolist() == [1, 0]
    assert not mask[1, 7] and mask[1, 6]
    assert tm["newest_doc_age_days"].iloc[0] == pytest.approx(-29.0)


def test_unknown_mode_raises():
    docs, emb = toy_docs()
    with pytest.raises(ValueError):
        tx.text_block(meta_at([("AAA", T0)]), docs, emb, "bogus")


def test_missing_source_and_unembedded_documents_are_skipped():
    docs, emb = toy_docs()
    docs.loc[docs["accession"] == "acc02", "source"] = "missing"
    del emb["index"]["acc01"]
    m = meta_at([("AAA", T0 + pd.Timedelta(days=100))])
    x, mask, _ = tx.text_block(m, docs, emb, "actual")
    assert ids(x)[0].tolist() == [-1] * 6 + [0, 3]


def test_meta_block_values_on_a_hand_example():
    ts = pd.Timestamp("2020-03-02 14:30", tz="UTC")
    docs = pd.DataFrame(dict(accession=["a1"], ticker=["AAA"], available_ts=pd.DatetimeIndex([ts]).as_unit("ns"), chars=[1000.0], nchunks=[2], source=["exhibit"]))
    emb = {"index": {"a1": 0}, "x": np.ones((1, 4), np.float32) / 2}
    m = meta_at([("AAA", ts + pd.Timedelta(days=73))])
    x, mask, tm = tx.text_block(m, docs, emb, "actual")
    mb = tm.attrs["meta_block"]
    assert mb.shape == (1, 8, 5)
    np.testing.assert_allclose(mb[0, 7], [np.log(1000), np.log(2), 1.0, 9 / 24, 0.2], rtol=1e-6)
    assert (mb[0, :7] == 0).all()
    docs["source"] = "primary"
    docs["available_ts"] = pd.DatetimeIndex([pd.Timestamp("2020-07-01 20:15", tz="UTC")]).as_unit("ns")
    m = meta_at([("AAA", pd.Timestamp("2020-07-01 20:15", tz="UTC"))])
    mb = tx.text_block(m, docs, emb, "actual")[2].attrs["meta_block"]
    np.testing.assert_allclose(mb[0, 7], [np.log(1000), np.log(2), 0.0, 16 / 24, 0.0], atol=1e-6)


def test_hard_assertion_fires_on_a_leak(monkeypatch):
    docs, emb = toy_docs()
    m = meta_at([("AAA", T0 + pd.Timedelta(days=95))])
    monkeypatch.setattr(tx, "window_slots", lambda st, c: tx.np.full((1, 8), 4))
    with pytest.raises(AssertionError):
        tx.text_block(m, docs, emb, "actual")


def test_pca_fits_on_training_documents_only():
    rng = np.random.default_rng(0)
    xtr = rng.normal(size=(30, 6)).astype(np.float32)
    xte = rng.normal(size=(5, 6)).astype(np.float32) + 10
    x = np.zeros((4, 8, 6), np.float32)
    mask = np.zeros((4, 8), bool)
    x[0, 7] = xtr[0]
    x[1, 6:] = xtr[:2]
    x[2, 7] = xtr[0]
    mask[0, 7] = mask[1, 6:] = mask[2, 7] = True
    u = tx.train_docs(x, mask)
    assert u.shape == (2, 6)
    p = tx.pca_fit(xtr, 3)
    np.testing.assert_allclose(p["mean"], xtr.mean(axis=0), atol=1e-6)
    assert p["components"].shape == (3, 6)
    z = tx.pca_apply(np.concatenate([x, np.zeros_like(x)])[:, :, :], np.concatenate([mask, mask]), p)
    assert z.shape == (8, 8, 3)
    assert (z[~np.concatenate([mask, mask])] == 0).all()
    p2 = tx.pca_fit(np.concatenate([xtr, xte]), 3)
    assert not np.allclose(p2["mean"], p["mean"])
    assert tx.pca_fit(xtr[:2], 5)["components"].shape[0] == 2


def synth(n=240, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    ar = rng.normal(size=(n, 8))
    fin = rng.normal(size=(n, 8, 4))
    fin[rng.random(fin.shape) < 0.2] = np.nan
    mask = rng.random((n, 8)) < 0.8
    mask[:, 7] = rng.random(n) < 0.9
    x = rng.normal(size=(n, 8, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    x[~mask] = 0
    mb = rng.normal(size=(n, 8, 5)).astype(np.float32)
    mb[~mask] = 0
    y = 0.5 * ar[:, -1] + 3 * x[:, 7, 0] + 0.3 * rng.normal(size=n)
    meta = pd.DataFrame({"origin": pd.date_range("2010-01-01", periods=n)})
    return ar, fin, meta, y, {"x": x, "mask": mask, "meta_block": mb}


def split(t, i):
    return {k: v[i] for k, v in t.items()}


@pytest.mark.parametrize("text_model,twin", [("ridge_text", "ridge"), ("meta_only", "ridge")])
def test_ridge_text_without_text_reproduces_ridge(text_model, twin):
    ar, fin, meta, y, t = synth()
    tr, te = np.arange(180), np.arange(180, 240)
    base = h.BASELINES[twin](ar[tr], fin[tr], meta.iloc[tr], y[tr], 0)(ar[te], fin[te], meta.iloc[te])
    got = MODELS[text_model](ar[tr], fin[tr], meta.iloc[tr], y[tr], {}, 0)(ar[te], fin[te], meta.iloc[te])
    assert np.array_equal(base, got)


def test_tsmixer_text_without_text_reproduces_tsmixer():
    ar, fin, meta, y, t = synth()
    tr, te = np.arange(180), np.arange(180, 240)
    cfg = {"epochs": 3}
    a = MODELS["tsmixer"](ar[tr], fin[tr], meta.iloc[tr], y[tr], cfg, 1)(ar[te], fin[te], meta.iloc[te])
    b = MODELS["tsmixer_text"](ar[tr], fin[tr], meta.iloc[tr], y[tr], {**cfg, "fusion": "attn"}, 1)(ar[te], fin[te], meta.iloc[te])
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ["ridge_text", "meta_only"])
def test_ridge_text_models_use_the_text(name):
    ar, fin, meta, y, t = synth()
    tr, te = np.arange(180), np.arange(180, 240)
    pred = MODELS[name](ar[tr], fin[tr], meta.iloc[tr], y[tr], {"text_dim": 8}, 0, split(t, tr))
    p = pred(ar[te], fin[te], meta.iloc[te], split(t, te))
    assert p.shape == (60,) and np.isfinite(p).all()
    shuffled = {**split(t, te), "x": split(t, te)["x"][::-1].copy(), "meta_block": split(t, te)["meta_block"][::-1].copy()}
    assert not np.allclose(p, pred(ar[te], fin[te], meta.iloc[te], shuffled))
    with pytest.raises(ValueError):
        pred(ar[te], fin[te], meta.iloc[te])


def test_ridge_text_beats_numeric_ridge_when_text_carries_signal():
    ar, fin, meta, y, t = synth(n=400)
    tr, te = np.arange(300), np.arange(300, 400)
    p = MODELS["ridge_text"](ar[tr], fin[tr], meta.iloc[tr], y[tr], {"text_dim": 16}, 0, split(t, tr))(ar[te], fin[te], meta.iloc[te], split(t, te))
    q = h.BASELINES["ridge"](ar[tr], fin[tr], meta.iloc[tr], y[tr], 0)(ar[te], fin[te], meta.iloc[te])
    assert np.mean((p - y[te]) ** 2) < np.mean((q - y[te]) ** 2)


@pytest.mark.parametrize("fusion", ["concat", "attn"])
def test_tsmixer_text_trains_fast_and_is_deterministic(fusion):
    ar, fin, meta, y, t = synth()
    tr, te = np.arange(180), np.arange(180, 240)
    cfg = {"fusion": fusion, "text_proj": 8}

    def go(seed):
        pred = MODELS["tsmixer_text"](ar[tr], fin[tr], meta.iloc[tr], y[tr], cfg, seed, split(t, tr))
        return pred, pred(ar[te], fin[te], meta.iloc[te], split(t, te))

    t0 = time.time()
    net, p = go(2)
    assert time.time() - t0 < 30
    assert p.shape == (60,) and np.isfinite(p).all()
    assert np.array_equal(p, go(2)[1])
    assert not np.array_equal(p, go(3)[1])
    assert np.mean((p - y[te]) ** 2) < np.mean(y[te] ** 2)
    other = {**split(t, te), "x": split(t, te)["x"][::-1].copy()}
    assert not np.allclose(p, net(ar[te], fin[te], meta.iloc[te], other))
    with pytest.raises(ValueError):
        net(ar[te], fin[te], meta.iloc[te])


def test_tsmixer_text_handles_all_masked_and_extreme_inputs():
    ar, fin, meta, y, t = synth()
    tr, te = np.arange(180), np.arange(180, 240)
    pred = MODELS["tsmixer_text"](ar[tr], fin[tr], meta.iloc[tr], y[tr], {"epochs": 2}, 0, split(t, tr))
    empty = {"x": np.zeros_like(t["x"][te]), "mask": np.zeros_like(t["mask"][te]), "meta_block": np.zeros_like(t["meta_block"][te])}
    assert np.isfinite(pred(ar[te], fin[te], meta.iloc[te], empty)).all()
    big = fin[te].copy()
    big[0, 7, 1] = 1e6
    p0 = pred(ar[te], fin[te], meta.iloc[te], split(t, te))
    p1 = pred(ar[te], big, meta.iloc[te], split(t, te))
    assert abs(p1[0] - p0[0]) < 1.0


def test_text_models_registered():
    assert set(TEXT_MODELS) <= set(MODELS) and set(TEXT_MODELS) <= set(DEFAULTS)
    assert DEFAULTS["ridge_text"]["text_dim"] == 32
    assert DEFAULTS["tsmixer_text"]["text_proj"] == 32 and DEFAULTS["tsmixer_text"]["fusion"] == "concat"


def write_text_files(base, universe, docs, emb, encoder="bge"):
    d = Path(base) / universe
    d.mkdir(parents=True, exist_ok=True)
    docs[["accession", "ticker", "available_ts", "chars", "source"]].to_parquet(d / "texts.parquet")
    acc = np.array(list(emb["index"]))
    np.savez(d / f"emb_{encoder}.npz", accession=acc, x=emb["x"], ntok=np.full(len(acc), 100), nchunks=docs["nchunks"].to_numpy())


def test_load_text_and_cache_roundtrip(tmp_path):
    docs, emb = toy_docs()
    write_text_files(tmp_path, "core", docs, emb)
    d2, e2 = tx.load_text("core", "bge", base=tmp_path)
    assert {"nchunks", "ntok"} <= set(d2.columns)
    assert e2["index"] == emb["index"] and np.array_equal(e2["x"], emb["x"])
    m = meta_at([("AAA", T0 + pd.Timedelta(days=95)), ("BBB", T0 + pd.Timedelta(days=60))])
    path = tmp_path / "c.npz"
    x, mask, tm = tx.cached_block(path, m, "core", "bge", "actual", base=tmp_path)
    x1, mask1, tm1 = tx.text_block(m, docs, emb, "actual")
    assert np.array_equal(x, x1) and np.array_equal(mask, mask1)
    x2, mask2, tm2 = tx.cached_block(path, m, "core", "bge", "actual", base=tmp_path)
    assert np.array_equal(x2, x) and np.array_equal(mask2, mask)
    np.testing.assert_array_equal(tm2.attrs["meta_block"], tm.attrs["meta_block"])
    assert tm2["n_docs"].tolist() == tm["n_docs"].tolist()
    assert tm2["newest_doc_ts"].tolist() == tm["newest_doc_ts"].tolist()
    m2 = meta_at([("AAA", T0 + pd.Timedelta(days=95)), ("BBB", T0 + pd.Timedelta(days=200))])
    x3, _, _ = tx.cached_block(path, m2, "core", "bge", "actual", base=tmp_path)
    assert not np.array_equal(x3, x)


def test_complete_jobs_and_coverage():
    comp = np.array([True, False, True, True, False, True])
    jobs = [(np.array([0, 1, 2]), [("val", np.array([3, 4])), ("test", np.array([1]))])]
    out, counts = rs.complete_jobs(jobs, comp)
    assert out[0][0].tolist() == [0, 2]
    assert [(n, i.tolist()) for n, i in out[0][1]] == [("val", [3])]
    assert counts == [{"train": [3, 2], "targets": {"val": [2, 1], "test": [1, 0]}}]
    with pytest.raises(SystemExit):
        rs.complete_jobs(jobs, np.zeros(6, bool))
    mask = np.zeros((4, 8), bool)
    mask[0] = True
    mask[1, :3] = True
    assert rs.coverage(mask) == {"n": 4, "full": 0.25, "partial": 0.25, "none": 0.5}


def test_config_hash_covers_text_options():
    a = rs.config_hash("ridge_text", {}, "core", "paper", "paper")
    assert a == rs.config_hash("ridge_text", {}, "core", "paper", "paper", None)
    t = {"encoder": "bge", "mode": "actual", "complete_only": False, "leak_ok": False}
    assert a != rs.config_hash("ridge_text", {}, "core", "paper", "paper", t)
    assert rs.config_hash("ridge_text", {}, "core", "paper", "paper", t) != rs.config_hash("ridge_text", {}, "core", "paper", "paper", {**t, "mode": "donor"})
    assert rs.config_hash("ridge_text", {}, "core", "paper", "paper", t) != rs.config_hash("ridge_text", {}, "core", "paper", "paper", {**t, "complete_only": True})


def fake_examples(root, universe="core", origin="paper"):
    tickers = ["AAA", "BBB", "CCC"]
    pe = pd.date_range("2010-03-31", "2020-12-31", freq="QE")
    rng = np.random.default_rng(0)
    rows, ar, fin, y = [], [], [], []
    for t in tickers:
        z = rng.normal(size=len(pe) + 8)
        for j, p in enumerate(pe):
            ann = p + pd.Timedelta(days=40)
            org = p - pd.Timedelta(days=45) + pd.Timedelta(hours=21)
            rows.append(dict(ticker=t, period_end=p, fy=p.year, fp=f"Q{p.quarter}", origin=(p - pd.Timedelta(days=45)).normalize(), origin_ts=org, announce_ts=ann, lag_announce_ts=org - pd.Timedelta(days=60), lag_fin_ts=org - pd.Timedelta(days=60), year=p.year, qblock=f"{p.year}Q{p.quarter}", mean_known=0.0))
            ar.append(z[j:j + 8])
            fin.append(rng.normal(size=(8, h.K)))
            y.append(0.5 * z[j + 7] + 0.3 * rng.normal())
    meta = pd.DataFrame(rows)
    for c in ["period_end", "origin", "origin_ts", "announce_ts", "lag_announce_ts", "lag_fin_ts"]:
        meta[c] = pd.DatetimeIndex(meta[c]).tz_localize("UTC").as_unit("ns") if c.endswith("_ts") else pd.DatetimeIndex(meta[c]).as_unit("ns")
    y = np.array(y)
    blocks = {"ar": np.array(ar), "fin": np.array(fin), "y_sue": y, "y_pct": y, "y_raw": y, "fin_names": h.FIN_NAMES}
    out = Path(root) / "runs" / "surprise" / universe / origin
    h.save_examples(blocks, meta, out)
    return out, meta


def fake_text(base, meta, universe="core"):
    rng = np.random.default_rng(1)
    rows = []
    for t in sorted(meta["ticker"].unique()):
        for p in pd.date_range("2008-03-31", "2021-03-31", freq="QE"):
            rows.append(dict(ticker=t, available_ts=(p + pd.Timedelta(days=39, hours=14)).tz_localize("UTC"), chars=2000.0 + rng.integers(0, 500), nchunks=2, source="exhibit"))
    docs = pd.DataFrame(rows)
    docs["accession"] = [f"a{i:04d}" for i in range(len(docs))]
    docs["available_ts"] = pd.DatetimeIndex(docs["available_ts"]).as_unit("ns")
    x = rng.normal(size=(len(docs), 12)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    write_text_files(base, universe, docs, {"index": {a: i for i, a in enumerate(docs["accession"])}, "x": x})


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    out, meta = fake_examples(tmp_path)
    fake_text(tmp_path / "data" / "text", meta)
    monkeypatch.setattr(rs, "root", tmp_path)
    monkeypatch.setattr(tx, "TEXT_DIR", tmp_path / "data" / "text")
    return tmp_path, out


def go(args):
    a = rs.parser().parse_args(args)
    if a.leak_ok:
        a.note = (a.note + " leak_ok").strip()
    return a, rs.run(a)


def test_runner_end_to_end_text_and_complete_only(sandbox):
    tmp, out = sandbox
    a, res = go(["--model", "ridge_text", "--trial", "t1", "--text", "bge", "--text-dim", "4"])
    assert (out / "text_bge_actual.npz").exists()
    assert res["data_hash"].count(":") == 1
    met = json.loads((tmp / "runs" / "surprise" / "trials" / "t1" / "metrics.json").read_text())
    cov = met["text_coverage"]["examples"]
    assert cov["n"] == 132 and cov["full"] + cov["partial"] + cov["none"] == pytest.approx(1.0)
    assert "complete_only" not in met
    cfg = json.loads((tmp / "runs" / "surprise" / "trials" / "t1" / "config.json").read_text())
    assert cfg["text"]["encoder"] == "bge" and cfg["cfg"]["text_dim"] == 4

    a, res2 = go(["--model", "ridge_text", "--trial", "t2", "--text", "bge", "--text-dim", "4", "--complete-only"])
    met2 = json.loads((tmp / "runs" / "surprise" / "trials" / "t2" / "metrics.json").read_text())
    assert met2["text_coverage"]["scored"]["full"] == 1.0
    assert met2["complete_only"][0]["train"][1] <= met2["complete_only"][0]["train"][0]
    assert res2["config_hash"] != res["config_hash"]

    a, res3 = go(["--model", "tsmixer_text", "--trial", "t3", "--text", "bge", "--text-mode", "donor", "--fusion", "attn", "--text-proj", "4", "--config", '{"epochs": 2}'])
    assert np.isfinite(res3["pooled"]["mse"])
    with pytest.raises(SystemExit):
        go(["--model", "ridge_text", "--trial", "t4", "--text", "bge", "--text-mode", "shifted"])
    a, res5 = go(["--model", "ridge_text", "--trial", "t5", "--text", "bge", "--text-mode", "shifted", "--leak-ok"])
    assert "leak_ok" in a.note
    with pytest.raises(SystemExit):
        go(["--model", "ridge", "--trial", "t6", "--complete-only"])


def test_runner_without_text_matches_text_twin_and_has_no_text_fields(sandbox):
    tmp, out = sandbox
    a, plain = go(["--model", "ridge", "--trial", "p1"])
    a, twin = go(["--model", "ridge_text", "--trial", "p2"])
    assert plain["pooled"] == twin["pooled"]
    assert ":" not in plain["data_hash"]
    met = json.loads((tmp / "runs" / "surprise" / "trials" / "p1" / "metrics.json").read_text())
    assert "text_coverage" not in met and "complete_only" not in met
    assert "text" not in json.loads((tmp / "runs" / "surprise" / "trials" / "p1" / "config.json").read_text())
    a, with_text = go(["--model", "ridge", "--trial", "p3", "--text", "bge"])
    assert with_text["pooled"] == plain["pooled"]
