import pytest
import torch

from pipeline.train import conditioning, rows


def chunks(n=5, l=6, d=3):
    z = torch.arange(n * l * d, dtype=torch.float32).reshape(n, l, d)
    tm = torch.arange(l) < torch.tensor([1, 4, 2, 6, 3])[:, None]
    return z, tm


def test_rows_trims_shared_padding():
    z, tm = chunks()
    b = torch.tensor([0, 2, 4])
    zb, kw = rows(z, {"text_mask": tm, "meta_mask": torch.ones(5, dtype=torch.bool), "age": torch.zeros(5, 6, dtype=torch.long)}, b)
    assert zb.shape == (3, 3, 3) and torch.equal(zb, z[b, :3])
    assert torch.equal(kw["text_mask"], tm[b, :3]) and kw["meta_mask"].shape == (3,) and kw["age"].shape == (3, 3)
    # a hole is kept, only columns past the last one in use go
    holed = tm.clone()
    holed[0] = torch.tensor([False, False, False, False, True, False])
    assert rows(z, {"text_mask": holed}, b)[0].shape == (3, 5, 3)
    assert rows(z, {"text_mask": torch.zeros_like(tm)}, b)[0].shape == (3, 0, 3)
    # pooled vectors and no extra inputs pass through untouched
    assert torch.equal(rows(z[:, 0], {"text_mask": tm[:, :1]}, b)[0], z[b, 0])
    zb, kw = rows(z, None, b)
    assert torch.equal(zb, z[b]) and kw == {}


def test_conditioning_variants():
    z, tm = chunks()
    donor = torch.tensor([3, 0, 4, 1, 2])
    for v, want_text, want_meta in [("meta", torch.zeros_like(tm), True), ("text", tm, True), ("text_only", tm, False)]:
        zz, kw = conditioning(v, z, tm)
        assert zz is z and torch.equal(kw["text_mask"], want_text) and (kw["meta_mask"] == want_meta).all()
    zz, kw = conditioning("mismatch", z, tm, donor)
    # the donor's chunks travel with the donor's mask; metadata is never part of the swap
    assert torch.equal(zz, z[donor]) and torch.equal(kw["text_mask"], tm[donor]) and kw["meta_mask"].all()
    assert set(kw) == {"text_mask", "meta_mask"}
    with pytest.raises(ValueError):
        conditioning("pooled", z, tm)
