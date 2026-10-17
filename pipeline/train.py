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


@torch.no_grad()
def predict(model, cache, z, u, idx, horizon, event=None, batch=256):
    out = []
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        e = torch.ones(len(b), device=z.device) if event is None else event[b]
        out.append(model.tail(take(cache, b), z[b], u[b], e, horizon))
    return torch.cat(out)


def fit(model, cache, z, u, y0, target, tr, va, sel, taus, horizons, scales, cfg, seed):
    H = max(horizons)
    model.reset(seed)
    opt = torch.optim.AdamW(model.fusion.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    g = torch.Generator().manual_seed(seed)

    def val():
        p = pinball(predict(model, cache, z, u, va, H), y0[va], target[va], sel, taus, horizons).mean(dim=0)
        return p.tolist()

    hist = [{"epoch": 0, "train": float("nan"), "val": val()}]
    best, best_epoch, state, wait = float("inf"), 0, None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        perm = tr[torch.randperm(len(tr), generator=g).to(tr.device)]
        tot, n = 0.0, 0
        for i in range(0, len(perm), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            q = model.tail(take(cache, b), z[b], u[b], torch.ones(len(b), device=z.device), H)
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
