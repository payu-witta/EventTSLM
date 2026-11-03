import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from encoders.sentence import chunk_spans
from surprise import harness as h
from surprise.text import block_key, load_sft, read_block, save_block, select_slots, sft_block

YEARS = [str(y) for y in range(2016, 2022)]


def year_rows(meta, year):
    if year == "paper":
        sp = h.paper_split(meta)
        return sp["train"], np.concatenate([sp["val"], sp["test"]])
    y = int(year)
    va = np.flatnonzero((meta["period_end"].dt.year == y).to_numpy())
    tr = np.flatnonzero((meta["period_end"] < pd.Timestamp(f"{y}-01-01")).to_numpy())
    return h.purge(tr, va, meta), va


def split_parts(meta, tr, parts):
    order = tr[meta["origin_ts"].iloc[tr].argsort(kind="stable").to_numpy()]
    return np.array_split(order, parts)


def plan_docs(meta, docs, emb, year, parts):
    tr, va = year_rows(meta, year)
    d, sel, ok = select_slots(meta, docs, emb, "actual")
    part = np.full(len(meta), -2)
    part[va] = -1
    for k, g in enumerate(split_parts(meta, tr[ok[tr, -1]], parts)):
        part[g] = k
    acc = np.append(d["accession"].to_numpy(object), "")
    s = np.where(ok, sel, len(acc) - 1)
    groups = {}
    for role, k in [("train", k) for k in range(parts)] + [("val", -1)]:
        u = np.unique(acc[s[part == k]])
        groups[(role, k)] = u[u != ""]
    return tr, va, part, acc[s[tr, -1]], groups


def embed_year(ptr, groups, fit, embed, parts):
    out, curves = [], {}
    for k in range(parts):
        if len(groups[("train", k)]):
            enc, curves[str(k)] = fit(np.flatnonzero((ptr != k) & (ptr != -2)))
            out.append(("train", k, groups[("train", k)], embed(enc, groups[("train", k)])))
    if len(groups[("val", -1)]):
        enc, curves["all"] = fit(np.flatnonzero(ptr != -2))
        out.append(("val", -1, groups[("val", -1)], embed(enc, groups[("val", -1)])))
    return pack(out), curves


def pack(out):
    out = [o for o in out if len(o[2])]
    return {
        "accession": np.concatenate([o[2] for o in out]).astype(str),
        "x": np.concatenate([o[3][0] for o in out]).astype(np.float32),
        "ntok": np.concatenate([o[3][1] for o in out]),
        "nchunks": np.concatenate([o[3][2] for o in out]),
        "part": np.concatenate([np.full(len(o[2]), o[1]) for o in out]),
        "role": np.concatenate([np.full(len(o[2]), o[0]) for o in out])
    }


def freeze(st, keep=2):
    st.requires_grad_(False)
    layers = st[0].auto_model.encoder.layer[-keep:]
    layers.requires_grad_(True)
    return list(layers.parameters())


def wrap(tok):
    probe = tok("a")["input_ids"]
    j = tok.get_special_tokens_mask(probe, already_has_special_tokens=True).index(0)
    return probe[:j], probe[j + 1:]


def collate(tok, seqs):
    f = tok.pad({"input_ids": seqs}, padding=True, return_tensors="pt")
    if "token_type_ids" in tok.model_input_names:
        f["token_type_ids"] = torch.zeros_like(f["input_ids"])
    return f


class Reg(torch.nn.Module):
    def __init__(self, st, dim):
        super().__init__()
        self.st = st
        self.head = torch.nn.Linear(dim, 1)

    def forward(self, feats, owner, n):
        v = self.st(feats)["sentence_embedding"].float()
        c = torch.bincount(owner, minlength=n).clamp(min=1).unsqueeze(1)
        z = F.normalize(torch.zeros(n, v.shape[1], device=v.device).index_add(0, owner, v) / c, dim=1)
        return self.head(z).squeeze(1)


def fit_reg(enc, ids, y, params, snap, seed=0, epochs=2, lr=2e-5, head_lr=1e-3, bs=16, maxc=4, device="cpu"):
    st = enc.m
    pre, suf = wrap(st.tokenizer)
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s.to(p.device))
    torch.manual_seed(seed)
    net = Reg(st, enc.dim).to(device)
    opt = torch.optim.AdamW([{"params": params, "lr": lr}, {"params": net.head.parameters(), "lr": head_lr}])
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    g = torch.Generator().manual_seed(seed)
    yt = torch.tensor(np.asarray(y), dtype=torch.float32)
    curve = []
    st.train()
    for _ in range(epochs):
        tot = 0.0
        for b in torch.randperm(len(ids), generator=g).split(bs):
            seqs, owner = [], []
            for j, i in enumerate(b.tolist()):
                c = [pre + ids[i][s:e] + suf for s, e, _ in chunk_spans(len(ids[i]), enc.chunk, enc.overlap)[:maxc]]
                seqs += c
                owner += [j] * len(c)
            f = {k: v.to(device) for k, v in collate(st.tokenizer, seqs).items()}
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                pred = net(f, torch.tensor(owner, device=device), len(b))
            loss = F.mse_loss(pred.float(), yt[b].to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([*params, *net.head.parameters()], 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(b)
        curve.append(tot / len(ids))
    st.eval()
    return curve


def embed_texts(enc, texts, size=200):
    parts = [enc.encode(texts[i:i + size]) for i in range(0, len(texts), size)]
    return tuple(np.concatenate(c) for c in zip(*parts))


def year_of(meta, targets):
    return str(meta["period_end"].iloc[targets[0][1][0]].year)


def cached_sft_block(path, meta, universe, base, year, mode, part, root=None):
    key = hashlib.sha256(block_key(meta, universe, f"sft_{base}_{year}", mode, 0, root).encode() + part.astype(np.int8).tobytes()).hexdigest()
    if path.exists():
        x, mask, tmeta, got = read_block(path)
        if got == key:
            return x, mask, tmeta
    docs, z = load_sft(universe, base, year, root)
    x, mask, tmeta = sft_block(meta, docs, z, mode, part)
    save_block(path, x, mask, tmeta, key)
    return x, mask, tmeta


def year_blocks(out, meta, universe, base, mode, jobs, ev, root=None):
    years = ["paper"] if ev == "paper" else sorted({year_of(meta, j[1]) for j in jobs})
    by, paths, masks = {}, [], []
    for y in years:
        mine = jobs if ev == "paper" else [j for j in jobs if year_of(meta, j[1]) == y]
        need = np.unique(np.concatenate([np.concatenate([tr, *[i for _, i in t]]) for tr, t in mine]))
        full = load_sft(universe, base, y, root)[1]["row_part"]
        if len(full) != len(meta):
            raise ValueError(f"emb_sft_{base}_{y}.npz was built for {len(full)} examples, not {len(meta)}")
        part = np.full(len(meta), -2)
        part[need] = full[need]
        path = out / f"text_sft_{base}_{y}_{mode}.npz"
        x, mask, tmeta = cached_sft_block(path, meta, universe, base, y, mode, part, root)
        by[y] = {"x": x, "mask": mask, "meta_block": tmeta.attrs["meta_block"]}
        paths.append(path)
        masks.append(mask)
    text = by["paper"] if ev == "paper" else (lambda targets: by[year_of(meta, targets)])
    return text, np.logical_or.reduce(masks), paths
