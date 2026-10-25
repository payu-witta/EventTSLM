import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

from encoders import ENCODERS
from encoders.sentence import Sentence, chunk_spans
from encoders.transforms import fit_projection, project
from pipeline.eventtslm import build

MODEL = "BAAI/bge-small-en-v1.5"
REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SHORT = "Acme Corp announced that its board approved a $50 million share repurchase program on March 3."
LONG = " ".join(f"Segment {i} revenue was ${i * 7 % 900 + 100}.{i * 13 % 100:02d} million, up {i % 37 + 1} percent from {2000 + i % 25}." for i in range(150))
# one entry per registered encoder, so a new encoder fails here until it has a test config
CFG = {"sentence": {"name": "sentence", "model_id": MODEL, "revision": REV, "chunk": 448, "overlap": 32}}


@pytest.fixture(scope="module")
def st():
    return SentenceTransformer(MODEL, revision=REV, device="cpu")


@pytest.fixture(scope="module")
def enc():
    return Sentence(MODEL, REV, chunk=448, overlap=32, batch_size=64)


@pytest.fixture(scope="module")
def res(enc):
    return enc.encode([SHORT, LONG])


def test_projection_uses_train_stats_only():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (200, 16)) * np.linspace(3, 0.1, 16)
    test = rng.normal(5, 1, (50, 16))
    p = fit_projection(train, 4)
    z = project(train, p)
    assert z.shape == (200, 4)
    assert np.allclose(z.mean(0), 0, atol=1e-8) and np.allclose(z.std(0), 1, atol=1e-6)
    # test data is shifted, so it must not come out centered if the fit really ignored it
    assert np.abs(project(test, p).mean(0)).max() > 1
    assert np.array_equal(project(test, p), project(test, fit_projection(train, 4)))


def test_chunk_spans_hand_checked():
    assert chunk_spans(20, 8, 2) == [(0, 8, 8), (6, 14, 6), (12, 20, 6)]
    assert chunk_spans(9, 8, 2) == [(0, 8, 8), (6, 9, 1)]
    assert chunk_spans(6, 3, 0) == [(0, 3, 3), (3, 6, 3)]


@pytest.mark.parametrize("n,size,overlap", [(1, 8, 2), (7, 8, 2), (8, 8, 2), (9, 8, 2), (20, 8, 2), (21, 8, 0), (100, 16, 15), (4400, 448, 32)])
def test_chunk_spans_invariants(n, size, overlap):
    sp = chunk_spans(n, size, overlap)
    assert sum(w for _, _, w in sp) == n
    assert all(w > 0 for _, _, w in sp)
    assert sp[0][0] == 0 and sp[-1][1] == n
    assert all(e - s <= size for s, e, _ in sp)
    cover = np.zeros(n, int)
    for s, e, _ in sp:
        cover[s:e] += 1
    assert cover.min() >= 1
    for (_, e, _), (s2, _, _) in zip(sp, sp[1:]):
        assert e - s2 == overlap
    assert sp[0][2] == sp[0][1]


@pytest.mark.parametrize("n", [1, 5, 8])
def test_chunk_spans_one_window_when_it_fits(n):
    assert chunk_spans(n, 8, 2) == [(0, n, n)]


def test_chunk_spans_bad_args():
    with pytest.raises(ValueError):
        chunk_spans(0, 8, 2)
    with pytest.raises(ValueError):
        chunk_spans(10, 8, 8)
    with pytest.raises(ValueError):
        chunk_spans(10, 8, -1)


def test_chunked_matches_encode_for_short_text(st, res):
    x, ntok, nchunks = res
    ref = st.encode([SHORT], normalize_embeddings=True)
    assert np.allclose(x[0], ref[0], atol=1e-5)
    assert nchunks[0] == 1
    assert ntok[0] == len(st.tokenizer(SHORT, add_special_tokens=False)["input_ids"])


def test_chunked_long_text(st, res):
    x, ntok, nchunks = res
    assert x.dtype == np.float32 and x.shape == (2, 384)
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    assert ntok[1] == len(st.tokenizer(LONG, add_special_tokens=False)["input_ids"])
    assert ntok[1] > 448
    assert nchunks[1] == len(chunk_spans(ntok[1], 448, 32)) > 1


def test_chunked_empty_text_raises(enc):
    with pytest.raises(ValueError):
        enc.encode([SHORT, ""])


def test_whole_text_is_the_models_own_encode(st):
    x, ntok, nchunks = Sentence(MODEL, REV).encode([SHORT, LONG])
    assert np.array_equal(x, st.encode([SHORT, LONG], batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32))
    assert ntok[1] == len(st.tokenizer(LONG, add_special_tokens=False)["input_ids"]) and nchunks.tolist() == [1, 1]


def test_chunk_sequence(st, enc, res):
    out = enc.encode([SHORT, LONG], chunks=True)
    assert all(np.array_equal(a, b) for a, b in zip(out, res))
    x, ntok, nchunks, cx, cm = out
    assert cx.shape == (2, nchunks[1], 384) and cm.tolist() == [[True] + [False] * (nchunks[1] - 1), [True] * nchunks[1]]
    assert np.allclose(cx[0, 0], st.encode([SHORT], normalize_embeddings=True)[0], atol=1e-5)
    # weighting the chunks by the tokens each one adds gives back the document vector
    w = np.array([w for _, _, w in chunk_spans(ntok[1], 448, 32)])
    p = w @ cx[1]
    assert np.allclose(p / np.linalg.norm(p), x[1], atol=1e-5)


def test_whole_text_sequence_is_one_chunk():
    x, _, _, cx, cm = Sentence(MODEL, REV).encode([SHORT, LONG], chunks=True)
    assert cx.shape == (2, 1, 384) and np.array_equal(cx[:, 0], x) and cm.shape == (2, 1) and cm.all()


def test_registry_has_test_configs():
    assert set(CFG) == set(ENCODERS)


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_encoder_contract(name):
    e = build(ENCODERS, CFG[name])
    x, ntok, nchunks = e.encode([SHORT, LONG, SHORT])
    assert x.shape == (3, e.dim) and x.dtype == np.float32
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    assert np.array_equal(x[0], x[2])
    assert ntok.shape == nchunks.shape == (3,) and (ntok > 0).all() and (nchunks >= 1).all()
    assert np.array_equal(e.encode([SHORT, LONG, SHORT])[0], x)


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_encoder_chunk_contract(name):
    e = build(ENCODERS, CFG[name])
    out = e.encode([SHORT, LONG, SHORT], chunks=True)
    assert len(out) == 5 and all(np.array_equal(a, b) for a, b in zip(out, e.encode([SHORT, LONG, SHORT])))
    _, _, nchunks, cx, cm = out
    assert cx.shape == (3, nchunks.max(), e.dim) and cx.dtype == np.float32
    assert cm.shape == cx.shape[:2] and cm.dtype == bool and (cm.sum(1) == nchunks).all() and cm[:, 0].all()
    assert not cx[~cm].any() and np.allclose(np.linalg.norm(cx[cm], axis=1), 1, atol=1e-5)
    assert np.array_equal(cx[0], cx[2])
