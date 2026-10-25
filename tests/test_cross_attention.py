import pytest
import torch
import yaml

from fusion import FUSIONS
from fusion.cross_attention import CrossAttention
from pipeline.eventtslm import build

DIMS = {"d_text": 12, "d_meta": 4, "d_model": 20}


def make(dims=DIMS, **cfg):
    torch.manual_seed(0)
    return build(FUSIONS, {"name": "cross_attention"} | cfg, **dims)


def scramble(f, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in f.parameters():
            p.normal_(0, 0.3, generator=g)
    return f


def inputs(b=4, t=7, l=5, seed=2, d_text=DIMS["d_text"]):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(b, t, DIMS["d_model"], generator=g)
    z = torch.randn(b, l, d_text, generator=g)
    u = torch.randn(b, DIMS["d_meta"], generator=g)
    tm = torch.arange(l) < torch.randint(1, l + 1, (b,), generator=g)[:, None]
    return h, z, u, torch.ones(b, t, 1), tm


def junk(shape, seed=3):
    return 100 * torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def test_registry_and_config():
    cfg = yaml.safe_load("fusion:\n  name: cross_attention\n  max_chunks: 64\n  age_buckets: 0\n")["fusion"]
    f = build(FUSIONS, cfg, **DIMS)
    assert FUSIONS["cross_attention"] is CrossAttention
    assert f.kind == "hidden" and f.site == "last_block_input" and f.max_chunks == 64 and f.age is None
    assert f.n_heads == 4 and f.q.out_features == f.k.out_features == f.v.out_features == f.out.in_features == 256
    assert f.q.in_features == f.out.out_features == DIMS["d_model"] and f.k.in_features == DIMS["d_text"]
    assert f.meta.in_features == DIMS["d_meta"] and f.meta.out_features == 512
    assert 0 < torch.sigmoid(f.gate) < 0.05
    f = build(FUSIONS, cfg | {"d_fusion": 32, "n_heads": 8, "age_buckets": 5, "gate_init": -6.0}, **DIMS)
    assert f.n_heads == 8 and f.q.out_features == 32 and f.age.weight.shape == (5, 64)
    assert torch.sigmoid(f.gate) == torch.sigmoid(torch.tensor(-6.0))
    with pytest.raises(ValueError):
        build(FUSIONS, cfg | {"d_fusion": 30}, **DIMS)
    with pytest.raises(TypeError):
        build(FUSIONS, cfg | {"heads": 2}, **DIMS)


@pytest.mark.parametrize("b,t,l", [(1, 1, 1), (2, 7, 3), (5, 20, 9), (3, 4, 16)])
def test_shapes(b, t, l):
    f = scramble(make())
    h, z, u, m, tm = inputs(b, t, l)
    out, w = f(h, z, u, m, text_mask=tm, diagnostics=True)
    assert out.shape == h.shape and w.shape == (b, 4, t, 1 + l)
    plain = f(h, z, u, m, text_mask=tm)
    assert isinstance(plain, torch.Tensor) and torch.equal(plain, out)
    assert torch.allclose(w.sum(-1), torch.ones(b, 4, t))
    assert torch.allclose(f(h[-1:], z[-1:], u[-1:], m[-1:], text_mask=tm[-1:]), out[-1:], rtol=1e-5, atol=1e-6)
    # a pooled (B, d_text) vector is read as one chunk
    assert torch.allclose(f(h, z[:, 0], u, m), f(h, z[:, :1], u, m), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("d_text", [7, 384, 768, 1024])
def test_any_encoder_dim(d_text):
    dims = DIMS | {"d_text": d_text}
    h, z, u, m, tm = inputs(d_text=d_text)
    assert torch.equal(make(dims)(h, z, u, m, text_mask=tm), h)
    f = scramble(make(dims))
    out = f(h, z, u, m, text_mask=tm)
    assert out.shape == h.shape and torch.isfinite(out).all() and not torch.equal(out, h)
    with pytest.raises(RuntimeError):
        f(h, torch.randn(4, 5, d_text + 1), u, m, text_mask=tm)


@pytest.mark.parametrize("cfg", [{}, {"age_buckets": 4}, {"d_fusion": 16, "n_heads": 2}, {"query_norm": True}])
def test_zero_init_is_identity(cfg):
    f = make(**cfg)
    h, z, u, m, tm = inputs()
    age = torch.randint(0, 4, tm.shape) if "age_buckets" in cfg else None
    off = torch.zeros(len(h), dtype=torch.bool)
    for kw in [{}, {"text_mask": tm}, {"text_mask": ~tm}, {"text_mask": tm, "meta_mask": off}]:
        assert torch.equal(f(h, z, u, m, age=age, **kw), h)


def test_closed_gate_is_identity():
    f = scramble(make())
    h, z, u, m, tm = inputs()
    assert not torch.equal(f(h, z, u, m, text_mask=tm), h)
    with torch.no_grad():
        f.gate.fill_(float("-inf"))
    assert torch.sigmoid(f.gate) == 0
    assert torch.equal(f(h, z, u, m, text_mask=tm), h)


def test_metadata_only():
    f = scramble(make())
    h, z, u, m, tm = inputs()
    none = torch.zeros_like(tm)
    out, w = f(h, z, u, m, text_mask=none, diagnostics=True)
    assert torch.isfinite(out).all() and not torch.equal(out, h)
    assert (w[..., 0] == 1).all() and not w[..., 1:].any()
    # one token to attend to, so every position gets the same shift
    d = out - h
    assert torch.allclose(d, d[:, :1].expand_as(d), atol=1e-6)
    assert not torch.equal(f(h, z, 2 * u + 1, m, text_mask=none), out)
    assert torch.equal(f(h, junk(z.shape), u, m, text_mask=none), out)


def test_text_only_ignores_metadata():
    f = scramble(make())
    h, z, u, m, tm = inputs()
    off = torch.zeros(len(h), dtype=torch.bool)
    out, w = f(h, z, u, m, text_mask=tm, meta_mask=off, diagnostics=True)
    assert not torch.equal(out, h) and not w[..., 0].any()
    assert torch.equal(f(h, z, junk(u.shape), m, text_mask=tm, meta_mask=off), out)


def test_text_and_metadata_both_count():
    f = scramble(make())
    h, z, u, m, tm = inputs()
    out, w = f(h, z, u, m, text_mask=tm, diagnostics=True)
    assert (w[..., 0] > 0).all() and (w[..., 1:].sum(-1) > 0).all()
    assert not torch.equal(f(h, z, 2 * u + 1, m, text_mask=tm), out)
    assert not torch.equal(f(h, junk(z.shape), u, m, text_mask=tm), out)
    assert not torch.equal(f(h, z, u, m, text_mask=torch.zeros_like(tm)), out)
    assert not torch.equal(f(h, z, u, m, text_mask=tm, meta_mask=torch.zeros(len(h), dtype=torch.bool)), out)


def test_nothing_to_attend_is_finite_and_unchanged():
    f = scramble(make())
    h, z, u, m, tm = inputs()
    tm[1] = False
    mm = torch.ones(len(h), dtype=torch.bool)
    mm[1] = False
    out, w = f(h, z, u, m, text_mask=tm, meta_mask=mm, diagnostics=True)
    assert torch.isfinite(out).all() and torch.isfinite(w).all()
    assert torch.equal(out[1], h[1]) and not w[1].any()
    assert not torch.equal(out[0], h[0])
    out.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in f.parameters())
    f.zero_grad()
    out = f(h, z, u, m, text_mask=torch.zeros_like(tm), meta_mask=torch.zeros_like(mm))
    assert torch.equal(out, h)
    out.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() and not p.grad.any() for p in f.parameters())


def test_masked_chunks_get_no_attention():
    f = scramble(make())
    h, z, u, m, tm = inputs(b=6, l=8)
    assert not tm.all()
    out, w = f(h, z, u, m, text_mask=tm, diagnostics=True)
    assert not (w[..., 1:] * ~tm[:, None, None]).any()
    assert (w[..., 1:][tm[:, None, None].expand_as(w[..., 1:])] > 0).all()
    # what sits in a padded slot cannot matter
    assert torch.equal(f(h, torch.where(tm[..., None], z, junk(z.shape)), u, m, text_mask=tm), out)
    # nor can padding columns that no row uses
    tm[:, 5:] = False
    out = f(h, z, u, m, text_mask=tm)
    assert torch.allclose(f(h, z[:, :5], u, m, text_mask=tm[:, :5]), out, rtol=1e-5, atol=1e-5)


def test_query_norm():
    f = scramble(make(query_norm=True))
    h, z, u, m, tm = inputs()
    out = f(h, z, u, m, text_mask=tm)
    assert torch.isfinite(out).all() and not torch.equal(out, h)
    # the query side is invariant to the scale of the hidden states, so attention is too
    _, w = f(h, z, u, m, text_mask=tm, diagnostics=True)
    assert torch.allclose(f(1000 * h, z, u, m, text_mask=tm, diagnostics=True)[1], w, atol=1e-4)
    assert "norm.weight" in f.state_dict() and "norm.weight" not in make().state_dict()


def test_max_chunks():
    f = scramble(make(max_chunks=6))
    h, z, u, m, _ = inputs(l=7)
    with pytest.raises(ValueError):
        f(h, z, u, m)
    assert f(h, z[:, :6], u, m).shape == h.shape


def test_age_buckets():
    f = scramble(make(age_buckets=3))
    h, z, u, m, tm = inputs()
    a = torch.tensor([0, 2, 1, 2])
    out = f(h, z, u, m, text_mask=tm, age=a)
    assert torch.equal(f(h, z, u, m, text_mask=tm, age=a[:, None].expand(tm.shape)), out)
    assert not torch.equal(f(h, z, u, m, text_mask=tm, age=(a + 1) % 3), out)
    with pytest.raises(ValueError):
        f(h, z, u, m, text_mask=tm)
    with pytest.raises(ValueError):
        make()(h, z, u, m, text_mask=tm, age=a)


def test_state_round_trip(tmp_path):
    cfg = {"name": "cross_attention", "d_fusion": 64, "n_heads": 2, "gate_init": -3.0, "age_buckets": 3, "max_chunks": 64}
    f = scramble(build(FUSIONS, cfg, **DIMS))
    torch.save({"fusion": f.state_dict(), "fusion_config": cfg, "dims": DIMS}, tmp_path / "fusion.pt")
    ck = torch.load(tmp_path / "fusion.pt", weights_only=True)
    g = build(FUSIONS, ck["fusion_config"], **ck["dims"])
    g.load_state_dict(ck["fusion"])
    assert g.max_chunks == 64
    assert set(g.state_dict()) == {"gate", "q.weight", "q.bias", "k.weight", "v.weight", "v.bias", "meta.weight", "meta.bias", "out.weight", "out.bias", "age.weight"}
    h, z, u, m, tm = inputs()
    a = torch.randint(0, 3, tm.shape)
    mm = torch.tensor([True, False, True, True])
    for x, y in zip(f(h, z, u, m, text_mask=tm, meta_mask=mm, age=a, diagnostics=True), g(h, z, u, m, text_mask=tm, meta_mask=mm, age=a, diagnostics=True)):
        assert torch.equal(x, y)
    with pytest.raises(RuntimeError):
        build(FUSIONS, cfg | {"age_buckets": 0}, **DIMS).load_state_dict(ck["fusion"])
