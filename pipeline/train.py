import copy
import hashlib

import numpy as np
import torch


def pinball(q, y0, target, sel, taus, horizons):
    # q is (B, Q, H) in price units; sorted like the evaluation, then scored as endpoint returns
    qs = q.sort(dim=1).values[:, sel]
    out = []
    for h in horizons:
        e = (target[:, h - 1] / y0 - 1)[:, None] - (qs[:, :, h - 1] / y0[:, None] - 1)
        out.append(torch.maximum(taus * e, (taus - 1) * e).mean(dim=1))
    return torch.stack(out, dim=1)


def take(cache, i):
    return {k: v[i] for k, v in cache.items()}


# extra holds per-example fusion keywords (cross attention's text_mask, meta_mask, age)
def rows(z, extra, b):
    z, kw = z[b], take(extra or {}, b)
    if "text_mask" in kw and z.dim() == 3:
        # drop trailing chunk columns that are padding in every row of the batch
        used = kw["text_mask"].any(0).nonzero()
        n = int(used.max()) + 1 if len(used) else 0
        z = z[:, :n]
        kw |= {k: kw[k][:, :n] for k in ("text_mask", "age") if k in kw and kw[k].dim() == 2}
    return z, kw


# cross attention inputs per variant; metadata always stays with the recipient, a donor swap moves chunks and mask together
def conditioning(variant, z, text_mask, donor=None):
    if variant not in ("meta", "text", "mismatch", "text_only"):
        raise ValueError(f"unknown variant {variant}")
    if variant == "meta":
        text_mask = torch.zeros_like(text_mask)
    if variant == "mismatch":
        z, text_mask = z[donor], text_mask[donor]
    return z, {"text_mask": text_mask, "meta_mask": torch.full((len(z),), variant != "text_only", device=z.device)}


@torch.no_grad()
def predict(model, cache, z, u, idx, horizon, event=None, batch=256, extra=None):
    out = []
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        e = torch.ones(len(b), device=z.device) if event is None else event[b]
        zb, kw = rows(z, extra, b)
        out.append(model.tail(take(cache, b), zb, u[b], e, horizon, **kw))
    return torch.cat(out)


def fit(model, cache, z, u, y0, target, tr, va, sel, taus, horizons, scales, cfg, seed, extra=None):
    H = max(horizons)
    model.reset(seed)
    opt = torch.optim.AdamW(model.fusion.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    g = torch.Generator().manual_seed(seed)

    def val():
        p = pinball(predict(model, cache, z, u, va, H, extra=extra), y0[va], target[va], sel, taus, horizons).mean(dim=0)
        return p.tolist()

    hist = [{"epoch": 0, "train": float("nan"), "val": val()}]
    best, best_epoch, state, wait = float("inf"), 0, None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        perm = tr[torch.randperm(len(tr), generator=g).to(tr.device)]
        tot, n = 0.0, 0
        for i in range(0, len(perm), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            zb, kw = rows(z, extra, b)
            q = model.tail(take(cache, b), zb, u[b], torch.ones(len(b), device=z.device), H, **kw)
            loss = (pinball(q, y0[b], target[b], sel, taus, horizons) / scales).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.fusion.parameters(), cfg["clip"])
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        v = val()
        hist.append({"epoch": epoch, "train": tot / n, "val": v})
        # strict improvement, so a tie keeps the earlier epoch; epoch 0 (the identity) is never selected
        if v[0] < best:
            best, best_epoch, state, wait = v[0], epoch, copy.deepcopy(model.fusion.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.fusion.load_state_dict(state)
    return hist, best_epoch


def weights_sha(module):
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def to_numpy(q):
    return np.ascontiguousarray(q.cpu().numpy().transpose(0, 2, 1))
