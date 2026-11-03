import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from surprise import harness as h
from surprise import sft
from surprise.text import select_slots

spec = importlib.util.spec_from_file_location("run_surprise", Path(__file__).resolve().parents[1] / "scripts" / "run_surprise.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

FIRMS = ["AAA", "BBB", "CCC"]
D = 6


def toy():
    rows, docs = [], []
    for f, t in enumerate(FIRMS):
        for j, p in enumerate(pd.period_range("2012Q1", "2019Q4", freq="Q")):
            pe = p.end_time.normalize()
            ann = pd.Timestamp(pe, tz="UTC") + pd.Timedelta(days=30 + f)
            rows.append({"ticker": t, "period_end": pe, "origin_ts": ann - pd.Timedelta(days=2), "announce_ts": ann})
            docs.append({"accession": f"{t}{j:02d}", "ticker": t, "available_ts": ann + pd.Timedelta(days=1), "chars": 1000.0 + j, "source": "exhibit"})
    meta = pd.DataFrame(rows)
    meta["year"] = meta["period_end"].dt.year
    for c in ["period_end", "origin_ts", "announce_ts"]:
        meta[c] = meta[c].dt.as_unit("ns")
    docs = pd.DataFrame(docs)
    docs["available_ts"] = pd.DatetimeIndex(docs["available_ts"]).as_unit("ns")
    docs["nchunks"] = 1
    emb = {"index": {a: i for i, a in enumerate(docs["accession"])}, "x": np.ones((len(docs), D), np.float32)}
    return meta, docs, emb


def stub_fit(log):
    def fit(rows):
        log.append(set(rows.tolist()))
        return {"id": len(log) - 1, "rows": set(rows.tolist())}, {"rows": len(rows)}
    return fit


def stub_embed(seen):
    def embed(enc, accs):
        seen.append((enc, list(accs)))
        x = np.full((len(accs), D), 1.0 + enc["id"], np.float32)
        return x, np.full(len(accs), 100), np.ones(len(accs), int)
    return embed


def test_parts_are_contiguous_in_time_and_cover_every_training_row_once():
    meta, docs, emb = toy()
    tr, va, part, label, groups = sft.plan_docs(meta, docs, emb, "2018", 3)
    got = [np.flatnonzero(part == k) for k in range(3)]
    with_doc = tr[label != ""]
    assert sorted(np.concatenate(got).tolist()) == sorted(with_doc.tolist())
    o = meta["origin_ts"]
    for a, b in zip(got[:-1], got[1:]):
        assert o.iloc[a].max() <= o.iloc[b].min()
    sizes = sorted(len(g) for g in got)
    assert sizes[-1] - sizes[0] <= 1
    assert (part[va] == -1).all()
    assert (part[tr[label == ""]] == -2).all()
    assert (part[np.setdiff1d(np.arange(len(meta)), np.concatenate([tr, va]))] == -2).all()


def test_year_rows_follow_the_harness_purge():
    meta, _, _ = toy()
    tr, va = sft.year_rows(meta, "2018")
    assert (meta["period_end"].iloc[va].dt.year == 2018).all() and len(va) == 12
    cut = meta["origin_ts"].iloc[va].min()
    assert (meta["announce_ts"].iloc[tr] <= cut).all()
    assert (meta["period_end"].iloc[tr] < pd.Timestamp("2018-01-01")).all()
    for q in h.chrono_folds(meta):
        if q[2].startswith("2018"):
            assert set(q[0].tolist()) >= set(tr.tolist())
    ptr, pva = sft.year_rows(meta, "paper")
    sp = h.paper_split(meta)
    assert ptr.tolist() == sp["train"].tolist()
    assert pva.tolist() == np.concatenate([sp["val"], sp["test"]]).tolist()


def test_no_document_is_embedded_by_an_encoder_that_saw_its_part_labels():
    meta, docs, emb = toy()
    tr, va, part, label, groups = sft.plan_docs(meta, docs, emb, "2018", 3)
    assert (label == "").sum() == 3
    log, seen = [], []
    arrays, curves = sft.embed_year(part[tr], groups, stub_fit(log), stub_embed(seen), 3)
    assert list(curves) == ["0", "1", "2", "all"]
    for k, (enc, accs) in enumerate(seen[:3]):
        assert not any(part[tr][i] == k for i in enc["rows"])
        assert set(accs) == set(groups[("train", k)])
    enc, accs = seen[3]
    assert enc["rows"] == set(np.flatnonzero(part[tr] != -2).tolist()) and set(accs) == set(groups[("val", -1)])
    key = list(zip(arrays["accession"], arrays["role"], arrays["part"].tolist()))
    assert len(key) == len(set(key))
    assert set(arrays["role"]) == {"train", "val"}
    for k in range(3):
        d, sel, ok = select_slots(meta.iloc[tr[part[tr] == k]], docs, emb, "actual")
        assert set(d["accession"].to_numpy()[sel[ok]]) == set(groups[("train", k)])
        assert set(arrays["accession"][(arrays["role"] == "train") & (arrays["part"] == k)]) == set(groups[("train", k)])
    both = [set(groups[("train", k)]) for k in range(3)]
    assert (both[0] & both[1]) or (both[1] & both[2])
    shared = sorted(both[0] & both[1])[0]
    assert int(((arrays["accession"] == shared) & (arrays["role"] == "train")).sum()) >= 2


def test_validation_documents_come_from_the_all_rows_encoder():
    meta, docs, emb = toy()
    tr, va, part, label, groups = sft.plan_docs(meta, docs, emb, "2018", 3)
    arrays, _ = sft.embed_year(part[tr], groups, stub_fit([]), stub_embed([]), 3)
    val = arrays["role"] == "val"
    assert (arrays["x"][val] == 1.0 + 3).all()
    assert (arrays["part"][val] == -1).all()
    assert not (arrays["x"][~val] == 4.0).any()
    assert set(arrays["accession"][val]) == set(groups[("val", -1)])
    assert len(va) == 12


def tiny():
    v = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *"abcdefgh"])}
    tok = BertTokenizer(vocab=v)
    cfg = BertConfig(vocab_size=len(v), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)
    torch.manual_seed(0)

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.auto_model = BertModel(cfg)
            self.tokenizer = tok

        def forward(self, f):
            hs = self.auto_model(input_ids=f["input_ids"], attention_mask=f["attention_mask"]).last_hidden_state
            m = f["attention_mask"].unsqueeze(-1).float()
            return {"sentence_embedding": (hs * m).sum(1) / m.sum(1)}

    class St(torch.nn.Sequential):
        def __init__(self):
            super().__init__(Core())
            self.tokenizer = tok

        def forward(self, f):
            return self[0](f)

    return SimpleNamespace(m=St(), chunk=6, overlap=2, dim=16)


def test_head_and_pooling_run_on_a_tiny_random_bert():
    enc = tiny()
    params = sft.freeze(enc.m, keep=1)
    assert len(params) == len(list(enc.m[0].auto_model.encoder.layer[-1].parameters()))
    assert not any(p.requires_grad for p in enc.m[0].auto_model.encoder.layer[0].parameters())
    assert not enc.m[0].auto_model.embeddings.word_embeddings.weight.requires_grad
    tok = enc.m.tokenizer
    pre, suf = sft.wrap(tok)
    assert (pre, suf) == ([2], [3])
    net = sft.Reg(enc.m, 16)
    f = sft.collate(tok, [[2, 5, 6, 3], [2, 7, 3], [2, 8, 9, 10, 3]])
    out = net(f, torch.tensor([0, 0, 1]), 2)
    assert out.shape == (2,)
    out.sum().backward()
    assert all(p.grad is not None for p in params) and net.head.weight.grad is not None


def test_fit_reg_trains_resets_and_is_seeded():
    enc = tiny()
    params = sft.freeze(enc.m, keep=2)
    snap = [p.detach().clone() for p in params]
    rng = np.random.default_rng(0)
    ids = [rng.integers(5, 13, n).tolist() for n in (3, 9, 14, 20, 7, 11)]
    y = [0.5, -1.0, 2.0, 1.0, -0.5, 0.0]
    frozen = enc.m[0].auto_model.embeddings.word_embeddings.weight.detach().clone()
    c1 = sft.fit_reg(enc, ids, y, params, snap, seed=3, epochs=4, bs=2, maxc=2)
    after = [p.detach().clone() for p in params]
    c2 = sft.fit_reg(enc, ids, y, params, snap, seed=3, epochs=4, bs=2, maxc=2)
    assert len(c1) == 4 and c1[-1] < c1[0]
    assert c1 == pytest.approx(c2)
    assert any(not torch.equal(a, s) for a, s in zip(after, snap))
    assert torch.equal(frozen, enc.m[0].auto_model.embeddings.word_embeddings.weight)
    assert not enc.m.training


def write_text_dir(tmp, meta, docs, year):
    emb = {"index": {a: i for i, a in enumerate(docs["accession"])}, "x": np.ones((len(docs), D), np.float32)}
    tr, va, part, label, groups = sft.plan_docs(meta, docs, emb, year, 3)
    arrays, _ = sft.embed_year(part[tr], groups, stub_fit([]), stub_embed([]), 3)
    arrays["row_part"] = part
    d = tmp / "text" / "toyu"
    d.mkdir(parents=True, exist_ok=True)
    docs.drop(columns=["nchunks"]).to_parquet(d / "texts.parquet")
    np.savez(d / f"emb_sft_bge_{year}.npz", **arrays)
    return d, arrays


def folds_of(meta, year):
    return [(tr, [(f"fold{q}", va)]) for tr, va, q in h.chrono_folds(meta) if q.startswith(year)]


def test_year_blocks_cache_path_values_and_missing_file(tmp_path):
    meta, docs, emb = toy()
    d, arrays = write_text_dir(tmp_path, meta, docs, "2018")
    jobs = folds_of(meta, "2018")
    out = tmp_path / "runs"
    out.mkdir()
    text, mask, paths = sft.year_blocks(out, meta, "toyu", "bge", "actual", jobs, "chrono", tmp_path / "text")
    assert paths == [out / "text_sft_bge_2018_actual.npz"] and paths[0].exists()
    tr, targets = jobs[1]
    blk = text(targets)
    assert blk["x"].shape == (len(meta), 8, D) and blk["mask"].dtype == bool
    ids = targets[0][1]
    assert (blk["x"][ids][blk["mask"][ids]] == 4.0).all()
    part = np.load(d / "emb_sft_bge_2018.npz")["row_part"]
    trained = tr[part[tr] >= 0]
    for i in trained[:5]:
        if blk["mask"][i].any():
            assert (blk["x"][i][blk["mask"][i]] == 1.0 + part[i]).all()
    used = np.concatenate([np.concatenate([t, *[i for _, i in tg]]) for t, tg in jobs])
    outside = np.setdiff1d(np.arange(len(meta)), used)
    assert not blk["mask"][outside].any()
    assert mask.shape == (len(meta), 8)
    m1 = paths[0].stat().st_mtime_ns
    sft.year_blocks(out, meta, "toyu", "bge", "actual", jobs, "chrono", tmp_path / "text")
    assert paths[0].stat().st_mtime_ns == m1
    with pytest.raises(FileNotFoundError, match="emb_sft_bge_2019"):
        sft.year_blocks(out, meta, "toyu", "bge", "actual", jobs + folds_of(meta, "2019"), "chrono", tmp_path / "text")
    with pytest.raises(ValueError, match="not supported"):
        sft.year_blocks(out, meta, "toyu", "bge", "donor", jobs, "chrono", tmp_path / "text")


def test_fit_predict_hands_each_fold_its_year_text(tmp_path):
    meta, docs, emb = toy()
    write_text_dir(tmp_path, meta, docs, "2018")
    jobs = folds_of(meta, "2018")
    out = tmp_path / "runs"
    out.mkdir()
    text, _, _ = sft.year_blocks(out, meta, "toyu", "bge", "actual", jobs, "chrono", tmp_path / "text")
    n = len(meta)
    blocks = {"ar": np.zeros((n, 2, 1)), "fin": np.zeros((n, 3)), "y_sue": np.zeros(n)}
    got = []

    def fit(ar, fin, m, y, seed, text=None):
        got.append(text["x"].shape)
        return lambda ar, fin, m, text=None: np.zeros(len(m))

    df = rs.fit_predict(fit, blocks, meta, jobs, 0, text)
    assert len(got) == len(jobs) and set(df["split"]) == {t[0][0] for _, t in jobs}
    assert got[0] == (len(jobs[0][0]), 8, D)


sc_spec = importlib.util.spec_from_file_location("sft_encoder", Path(__file__).resolve().parents[1] / "scripts" / "sft_encoder.py")
sc = importlib.util.module_from_spec(sc_spec)
sc_spec.loader.exec_module(sc)


def script_args(**kw):
    return SimpleNamespace(**{"parts": 3, "seed": 0, "epochs": 1, "lr": 2e-5, "head_lr": 1e-3, "device": "cpu", **kw})


def test_script_year_runs_end_to_end_on_the_tiny_bert():
    meta, docs, emb = toy()
    rng = np.random.default_rng(0)
    docs["sha"] = docs["accession"]
    bodies = {a: " ".join(rng.choice(list("abcdefgh"), 20)) for a in docs["accession"]}
    enc = tiny()
    enc.encode = lambda texts: (np.tile(np.eye(16, dtype=np.float32)[0], (len(texts), 1)), np.full(len(texts), 20), np.full(len(texts), 3))
    params = sft.freeze(enc.m)
    snap = [p.detach().cpu().clone() for p in params]
    y = rng.normal(size=len(meta))
    tr, va, arrays, curves, secs = sc.run_year(script_args(), meta, docs, emb, bodies, enc, params, snap, "2018", y)
    assert list(curves) == ["0", "1", "2", "all"]
    assert all(len(c["loss"]) == 1 and np.isfinite(c["loss"]).all() for c in curves.values())
    assert curves["all"]["rows"] == int((arrays["row_part"][tr] >= 0).sum())
    assert curves["0"]["rows"] + curves["1"]["rows"] + curves["2"]["rows"] == 2 * curves["all"]["rows"]
    assert set(arrays) == {"accession", "x", "ntok", "nchunks", "part", "role", "row_part"}


def test_script_dry_run_prints_the_counts(tmp_path, monkeypatch, capsys):
    meta, docs, emb = toy()
    ex = tmp_path / "runs" / "surprise" / "toyu" / "paper"
    ex.mkdir(parents=True)
    m = meta.copy()
    m["origin"] = m["origin_ts"]
    m["lag_announce_ts"] = m["announce_ts"]
    m["lag_fin_ts"] = m["announce_ts"]
    m.to_parquet(ex / "examples.parquet")
    d = tmp_path / "data" / "text" / "toyu"
    d.mkdir(parents=True)
    docs.drop(columns=["nchunks"]).to_parquet(d / "texts.parquet")
    np.savez(d / "emb_bge.npz", accession=docs["accession"].to_numpy(str), x=emb["x"], ntok=np.full(len(docs), 5), nchunks=np.ones(len(docs), int))
    monkeypatch.setattr(sc, "root", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sft_encoder.py", "--universe", "toyu", "--base", "bge", "--year", "2018", "--dry-run"])
    sc.main()
    out = capsys.readouterr().out
    tr, va = sft.year_rows(meta, "2018")
    assert f"year 2018: train rows {len(tr)}, with a label document {len(tr) - 3}, val rows {len(va)}" in out
