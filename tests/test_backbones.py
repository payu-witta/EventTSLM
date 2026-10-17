import numpy as np
import pytest
import torch

from backbones import BACKBONES
from pipeline.eventtslm import build

# one entry per registered backbone, so a new backbone fails here until it has a test config
CFG = {"exaone": {"name": "exaone"}, "timestral": {"name": "timestral"}}
H = 20


@pytest.fixture(scope="module", params=sorted(BACKBONES))
def bb(request):
    return build(BACKBONES, CFG[request.param])


def prices(n=4, length=260, seed=0):
    rng = np.random.default_rng(seed)
    return (100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, length)), axis=1))).astype(np.float32)


def test_registry_has_test_configs():
    assert set(CFG) == set(BACKBONES)


def test_predict_contract(bb):
    ctx = prices()
    levels, q = bb.predict(ctx, H)
    assert bb.name and isinstance(bb.sites, tuple)
    assert np.all(np.diff(levels) > 0) and np.isclose(levels, 0.5).any()
    assert q.shape == (4, H, len(levels)) and q.dtype == np.float32 and np.isfinite(q).all()
    assert np.array_equal(q, bb.predict(ctx, H)[1])


def test_site_contract(bb):
    if not bb.sites:
        pytest.skip(f"{bb.name} has no hidden-state site")
    ctx = torch.tensor(prices(), device=bb.device)
    with torch.no_grad():
        full = bb.forward(ctx, H)
        assert torch.equal(bb.forward(ctx, H, lambda x: x), full)
        assert not torch.equal(bb.forward(ctx, H, lambda x: 1.1 * x), full)
    state = bb.prefix(ctx, H)
    h = state["h"].clone().requires_grad_(True)
    q = bb.tail(state, H, h)
    assert q.shape == (4, len(bb.levels), H) and torch.equal(q.detach(), full)
    assert h.shape[-1] == bb.d_model and state["tokens"].shape == h.shape[:2]
    q.sum().backward()
    assert h.grad.abs().sum() > 0
