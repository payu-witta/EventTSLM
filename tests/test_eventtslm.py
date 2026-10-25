import numpy as np
import pytest
import torch

from backbones.exaone import Exaone
from encoders.sentence import Sentence
from pipeline.evaluate import COMMON_LEVELS, losses
from pipeline.eventtslm import EventTSLM
from pipeline.train import conditioning, fit, pinball, predict, take, to_numpy, weights_sha

CKPT = "LG-AI-Research/EXAONE-Forecast-for-Finance-1.0"
REV = "e9d7c4e8dcbbb5d0b559c41fddeb409dac152c53"


@pytest.fixture(scope="module")
def model():
    return EventTSLM(Exaone(CKPT, REV, device="cpu"), {"name": "film"}, 384, 4)


@pytest.fixture(scope="module")
def enc():
    return Sentence("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", chunk=32, overlap=4)


def chunks(enc):
    texts = [" ".join(f"Unit {j} revenue rose {j * 7 % 40} percent." for j in range(k)) for k in [1, 6, 12, 3, 17, 9]]
    _, _, nchunks, x, m = enc.encode(texts, chunks=True)
    assert not m.all() and (m.sum(1) == nchunks).all()
    return torch.tensor(x), torch.tensor(m)


def batch(n=6, seed=0):
    rng = np.random.default_rng(seed)
    path = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 280)), axis=1))
    g = torch.Generator().manual_seed(seed)
    z = torch.nn.functional.normalize(torch.randn(n, 384, generator=g), dim=-1)
    return torch.tensor(path[:, :260], dtype=torch.float32), torch.tensor(path[:, 260:], dtype=torch.float32), z, torch.randn(n, 4, generator=g)


def native(model, ctx):
    with torch.no_grad():
        return model.backbone.model(context=ctx, num_output_patches=2).quantile_preds[..., :20]


def scramble(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.fusion.parameters():
            p.copy_(0.05 * torch.randn(p.shape, generator=g))


def test_zero_init_is_identity(model):
    model.reset(0)
    ctx, _, z, u = batch()
    with torch.no_grad():
        q = model.forward(ctx, z, u, torch.ones(len(ctx)), 20)
    assert torch.equal(q, native(model, ctx))
    assert torch.equal(predict(model, model.backbone.prefix(ctx, 20), z, u, torch.arange(len(ctx)), 20), q)


def test_event_mask_bypasses_trained_adapter(model):
    scramble(model)
    ctx, _, z, u = batch()
    ev = torch.tensor([1.0, 0, 1, 0, 1, 0])
    with torch.no_grad():
        q = model.forward(ctx, z, u, ev, 20)
    nat = native(model, ctx)
    assert torch.equal(q[ev == 0], nat[ev == 0])
    assert (q[ev == 1] - nat[ev == 1]).abs().max() > 1e-3


def test_cached_matches_uncached_with_gradients(model):
    scramble(model)
    ctx, _, z, u = batch()
    ev = torch.ones(len(ctx))
    cache = model.backbone.prefix(ctx, 20)
    assert cache["h"].shape == (len(ctx), 20, model.backbone.d_model) and not cache["h"].requires_grad
    grads = []
    for f in [lambda: model.forward(ctx, z, u, ev, 20), lambda: model.tail(cache, z, u, ev, 20)]:
        model.fusion.zero_grad()
        q = f()
        q.square().mean().backward()
        grads.append((q.detach(), [p.grad.clone() for p in model.fusion.parameters()]))
    assert torch.allclose(grads[0][0], grads[1][0], rtol=1e-5, atol=1e-4)
    for a, b in zip(grads[0][1], grads[1][1]):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7)


def test_only_adapter_trains(model):
    model.reset(0)
    ctx, tgt, z, u = batch()
    sha = weights_sha(model.backbone.model)
    assert not any(p.requires_grad for p in model.backbone.model.parameters())
    assert not any(m.training for m in model.backbone.model.modules())
    opt = torch.optim.AdamW(model.fusion.parameters(), lr=1e-3, weight_decay=0.01)
    sel = [int(np.flatnonzero(np.isclose(model.backbone.levels, t))[0]) for t in COMMON_LEVELS]
    taus = torch.tensor(COMMON_LEVELS, dtype=torch.float32)
    cache = model.backbone.prefix(ctx, 20)
    seen = []
    for _ in range(2):
        q = model.tail(cache, z, u, torch.ones(len(ctx)), 20)
        loss = pinball(q, ctx[:, -1], tgt, sel, taus, [5, 20]).mean()
        opt.zero_grad()
        loss.backward()
        seen.append({k: p.grad.abs().max().item() for k, p in model.fusion.named_parameters()})
        opt.step()
    # the output layer starts at zero, so the first layer only gets a gradient after one step
    assert seen[0]["fc2.weight"] > 0 and seen[0]["fc2.bias"] > 0 and seen[0]["fc1.weight"] == 0
    assert seen[1]["fc1.weight"] > 0 and all(np.isfinite(list(s.values())).all() for s in seen)
    assert model.fusion.fc2.weight.abs().max() > 0
    assert weights_sha(model.backbone.model) == sha
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in model.fusion.parameters()}


def test_torch_pinball_matches_evaluator(model):
    scramble(model, 2)
    ctx, tgt, z, u = batch()
    with torch.no_grad():
        q = model.forward(ctx, z, u, torch.ones(len(ctx)), 20)
    sel = [int(np.flatnonzero(np.isclose(model.backbone.levels, t))[0]) for t in COMMON_LEVELS]
    p = pinball(q, ctx[:, -1], tgt, sel, torch.tensor(COMMON_LEVELS, dtype=torch.float32), [5, 20]).numpy()
    w = {"context": ctx.numpy(), "target": tgt.numpy(), "ticker": np.array(list("abcdef"), dtype=object), "origin": np.arange(6)}
    ref = losses(w, model.backbone.levels, np.sort(to_numpy(q), axis=-1), [5, 20])
    assert np.allclose(p[:, 0], ref[ref.h == 5]["pinball"], rtol=1e-4, atol=1e-7)
    assert np.allclose(p[:, 1], ref[ref.h == 20]["pinball"], rtol=1e-4, atol=1e-7)


def test_batch_rows_do_not_mix(model):
    scramble(model, 3)
    ctx, _, z, u = batch()
    cache = model.backbone.prefix(ctx, 20)
    with torch.no_grad():
        q = model.tail(cache, z, u, torch.ones(len(ctx)), 20)
        one = model.tail(take(cache, torch.arange(2, 3)), z[2:3], u[2:3], torch.ones(1), 20)
    assert torch.allclose(q[2:3], one, rtol=1e-5, atol=1e-4)


XCFG = {"name": "cross_attention", "max_chunks": 64, "age_buckets": 0}


def test_cross_attention_starts_as_native(model, enc):
    xa = EventTSLM(model.backbone, XCFG, 384, 4)
    assert xa.name == "EXAONE-EventTSLM-CrossAttention"
    ctx, _, _, u = batch()
    z, tm = chunks(enc)
    ev = torch.ones(len(ctx))
    cache = model.backbone.prefix(ctx, 20)
    nat = native(model, ctx)
    for v in ["meta", "text", "text_only", "mismatch"]:
        zz, kw = conditioning(v, z, tm, torch.arange(len(ctx)).roll(1))
        with torch.no_grad():
            q = xa.forward(ctx, zz, u, ev, 20, **kw)
            assert torch.equal(q, nat)
            assert torch.equal(xa.tail(cache, zz, u, ev, 20, **kw), q)
        assert torch.equal(predict(xa, cache, zz, u, torch.arange(len(ctx)), 20, extra=kw), q)


def test_cross_attention_trains_only_fusion(model, enc):
    xa = EventTSLM(model.backbone, XCFG, 384, 4)
    ctx, tgt, _, u = batch()
    z, tm = chunks(enc)
    # row 4 has metadata but no text, row 5 has nothing to attend to
    tm[4:] = False
    mm = torch.tensor([True] * 5 + [False])
    ev = torch.ones(len(ctx))
    sha = weights_sha(model.backbone.model)
    opt = torch.optim.AdamW(xa.fusion.parameters(), lr=1e-3, weight_decay=0.01)
    sel = [int(np.flatnonzero(np.isclose(model.backbone.levels, t))[0]) for t in COMMON_LEVELS]
    taus = torch.tensor(COMMON_LEVELS, dtype=torch.float32)
    cache = model.backbone.prefix(ctx, 20)
    seen = []
    for _ in range(2):
        q = xa.tail(cache, z, u, ev, 20, text_mask=tm, meta_mask=mm)
        loss = pinball(q, ctx[:, -1], tgt, sel, taus, [5, 20]).mean()
        opt.zero_grad()
        loss.backward()
        seen.append({k: p.grad.abs().max().item() for k, p in xa.fusion.named_parameters()})
        opt.step()
    # the output layer starts at zero, so everything before it only gets a gradient after one step
    assert seen[0]["out.weight"] > 0 and seen[0]["out.bias"] > 0
    assert all(v == 0 for k, v in seen[0].items() if not k.startswith("out."))
    assert all(v > 0 for v in seen[1].values()) and all(np.isfinite(list(s.values())).all() for s in seen)
    assert weights_sha(model.backbone.model) == sha
    assert all(not p.requires_grad and p.grad is None for p in model.backbone.model.parameters())
    assert not any(m.training for m in model.backbone.model.modules())
    assert not z.requires_grad and all(p.grad is None for p in enc.m.parameters())
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in xa.fusion.parameters()}
    nat = native(model, ctx)
    with torch.no_grad():
        q = xa.forward(ctx, z, u, ev, 20, text_mask=tm, meta_mask=mm)
        other = xa.forward(ctx, z, 2 * u + 1, ev, 20, text_mask=tm, meta_mask=mm)
    # a metadata-only row moves off native once trained, a row with nothing to attend to never does
    assert torch.equal(q[5], nat[5]) and (q[:5] - nat[:5]).abs().amax(dim=(1, 2)).min() > 0
    assert (other[4] - q[4]).abs().max() > 0 and torch.equal(other[5], nat[5])


def test_legacy_film_fit_and_predict(model):
    ctx, tgt, z, u = batch(12, seed=4)
    cache = model.backbone.prefix(ctx, 20)
    sel = [int(np.flatnonzero(np.isclose(model.backbone.levels, t))[0]) for t in COMMON_LEVELS]
    taus = torch.tensor(COMMON_LEVELS, dtype=torch.float32)
    cfg = {"lr": 1e-3, "weight_decay": 0.01, "clip": 1.0, "batch": 4, "epochs": 2, "patience": 5}
    tr, va = torch.arange(8), torch.arange(8, 12)
    hist, ep = fit(model, cache, z, u, ctx[:, -1], tgt, tr, va, sel, taus, [5, 20], torch.ones(2), cfg, 0)
    assert len(hist) == 3 and ep in (1, 2)
    q = predict(model, cache, z, u, va, 20, batch=3)
    with torch.no_grad():
        ref = torch.cat([model.tail(take(cache, b), z[b], u[b], torch.ones(len(b)), 20) for b in [va[:3], va[3:]]])
    assert torch.equal(q, ref)
    assert np.allclose(pinball(q, ctx[va, -1], tgt[va], sel, taus, [5, 20]).mean(dim=0).tolist(), hist[ep]["val"], rtol=1e-6)
    with pytest.raises(TypeError):
        predict(model, cache, z, u, va, 20, extra={"text_mask": torch.ones(12, 1, dtype=torch.bool)})


def test_fit_validates_with_extra(model, enc):
    xa = EventTSLM(model.backbone, XCFG, 384, 4)
    ctx, tgt, _, u = batch()
    z, extra = conditioning("text", *chunks(enc))
    cache = model.backbone.prefix(ctx, 20)
    sel = [int(np.flatnonzero(np.isclose(model.backbone.levels, t))[0]) for t in COMMON_LEVELS]
    taus = torch.tensor(COMMON_LEVELS, dtype=torch.float32)
    cfg = {"lr": 1e-2, "weight_decay": 0.01, "clip": 1.0, "batch": 2, "epochs": 2, "patience": 5}
    tr, va = torch.arange(4), torch.arange(4, 6)
    hist, ep = fit(xa, cache, z, u, ctx[:, -1], tgt, tr, va, sel, taus, [5, 20], torch.ones(2), cfg, 0, extra=extra)
    score = lambda e: pinball(predict(xa, cache, z, u, va, 20, extra=e), ctx[va, -1], tgt[va], sel, taus, [5, 20]).mean(dim=0).tolist()
    assert np.allclose(score(extra), hist[ep]["val"], rtol=1e-6)
    # without the mask the padded chunks would count, so validation must have used it
    assert not np.allclose(score(None), hist[ep]["val"], rtol=1e-6)
