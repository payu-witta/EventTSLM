import torch
from torch import nn


class CrossAttention(nn.Module):
    name = "CrossAttention"
    kind = "hidden"
    site = "last_block_input"

    def __init__(self, d_text, d_meta, d_model, d_fusion=256, n_heads=4, gate_init=-4.0, age_buckets=0, max_chunks=None, query_norm=False):
        super().__init__()
        if d_fusion % n_heads:
            raise ValueError("d_fusion must be divisible by n_heads")
        self.n_heads = n_heads
        self.max_chunks = max_chunks
        # EXAONE's states at the site have token norms near 1100, which saturates the softmax without it
        self.norm = nn.LayerNorm(d_model) if query_norm else None
        self.q = nn.Linear(d_model, d_fusion)
        # no text key bias, softmax ignores a shift shared by every chunk key so it would never learn
        self.k = nn.Linear(d_text, d_fusion, bias=False)
        self.v = nn.Linear(d_text, d_fusion)
        # metadata is one key/value token in front of the chunks; attended alone it gives every position
        # the same shift, so metadata-only attention is not query selective and cannot scale like FiLM
        self.meta = nn.Linear(d_meta, 2 * d_fusion)
        self.out = nn.Linear(d_fusion, d_model)
        # zero output layer, so the fusion starts as the exact identity
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.age = None
        if age_buckets:
            self.age = nn.Embedding(age_buckets, 2 * d_fusion)
            nn.init.zeros_(self.age.weight)

    # z: (B, L, d_text) chunk vectors from any encoder, or one pooled (B, d_text) vector; u: (B, d_meta) metadata;
    # text_mask (B, L) and meta_mask (B,) are True for tokens to attend to; age is (B,) or (B, L) bucket ids
    def forward(self, h, z, u, mask, text_mask=None, meta_mask=None, age=None, diagnostics=False):
        if z.dim() == 2:
            z = z[:, None]
        if self.max_chunks is not None and z.shape[1] > self.max_chunks:
            raise ValueError(f"{z.shape[1]} chunks, the fusion takes at most {self.max_chunks}")
        if text_mask is None:
            text_mask = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        if meta_mask is None:
            meta_mask = torch.ones(len(z), dtype=torch.bool, device=z.device)
        if (age is None) != (self.age is None):
            raise ValueError("age must be given exactly when the fusion has age buckets")
        k, v = self.k(z), self.v(z)
        if age is not None:
            ek, ev = self.age(age.reshape(len(age), -1)).chunk(2, -1)
            k, v = k + ek, v + ev
        mk, mv = self.meta(u).chunk(2, -1)
        k, v = torch.cat([mk[:, None], k], 1), torch.cat([mv[:, None], v], 1)
        keep = torch.cat([meta_mask[:, None], text_mask], 1)
        heads = lambda x: x.unflatten(-1, (self.n_heads, -1)).transpose(1, 2)
        q, k, v = heads(self.q(h if self.norm is None else self.norm(h))), heads(k), heads(v)
        a = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
        # finite fill, so a row with nothing to attend to gets uniform weights instead of nan and is zeroed below
        a = a.masked_fill(~keep[:, None, None], torch.finfo(a.dtype).min)
        has = keep.any(-1)
        w = a.softmax(-1) * has[:, None, None, None]
        o = (w @ v).transpose(1, 2).flatten(2)
        out = h + mask * has[:, None, None] * torch.sigmoid(self.gate) * self.out(o)
        return (out, w) if diagnostics else out
