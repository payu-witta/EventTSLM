import numpy as np
import pandas as pd
import pytest
import torch

from fusion import FUSIONS
from pipeline.eventtslm import build
from pipeline.events import cal, first_origin

# one entry per registered fusion, so a new fusion fails here until it has a test config
CFG = {"film": {"name": "film"}, "covariates": {"name": "covariates"}, "cross_attention": {"name": "cross_attention"}}
HIDDEN = sorted(k for k, c in FUSIONS.items() if c.kind == "hidden")
DIMS = {"d_text": 8, "d_meta": 3, "d_model": 16}
# text shape per row: film reads one pooled vector, cross attention a chunk sequence (one chunk would leave q and k untrained)
TEXT = {"film": (8,), "cross_attention": (4, 8)}


def test_registry_has_test_configs():
    assert set(CFG) == set(FUSIONS)
    assert all(c.kind in ("hidden", "covariates") for c in FUSIONS.values())


@pytest.mark.parametrize("name", HIDDEN)
def test_hidden_fusion_contract(name):
    torch.manual_seed(0)
    f = build(FUSIONS, CFG[name], **DIMS)
    g = torch.Generator().manual_seed(1)
    h, z, u = torch.randn(5, 7, 16, generator=g), torch.randn(5, *TEXT[name], generator=g), torch.randn(5, 3, generator=g)
    ones = torch.ones(5, 7, 1)
    assert isinstance(f.site, str)
    assert torch.equal(f(h, z, u, ones), h)
    with torch.no_grad():
        for p in f.parameters():
            p.normal_(0, 0.1, generator=g)
    out = f(h, z, u, ones)
    assert out.shape == h.shape and not torch.equal(out, h)
    m = torch.zeros(5, 7, 1)
    m[0] = 1
    off = f(h, z, u, m)
    assert torch.equal(off[1:], h[1:]) and not torch.equal(off[0], h[0])
    out.square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in f.parameters())


def test_covariates_fusion():
    f = build(FUSIONS, CFG["covariates"], context_len=5)
    s = pd.DatetimeIndex(cal.sessions_in_range("2023-03-06", "2023-03-31")).as_unit("ns")
    t = pd.DatetimeIndex([pd.Timestamp("2023-03-14 10:00", tz="America/New_York")]).tz_convert("UTC").as_unit("ns")
    ev = pd.DataFrame({"ticker": ["AAA"], "available_at": t, "event_id": ["e0"]})
    ev["origin"] = first_origin(ev["available_at"])
    w = {"ticker": np.array(["AAA", "BBB"], dtype=object), "origin": s.values[[6, 6]]}
    cov = f(ev, np.array([[2.0, 3.0]]), s, ["AAA", "BBB"], w)
    assert cov.shape == (2, 3, 5)
    assert cov[0, :, -1].tolist() == [2, 3, 1] and not cov[0, :, :-1].any() and not cov[1].any()
