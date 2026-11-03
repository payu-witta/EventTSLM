from pathlib import Path

import numpy as np
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2 import Chronos2Model
from transformers import AutoConfig

REPO = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
EXAONE_REPO = "LG-AI-Research/EXAONE-Forecast-for-Finance-1.0"
EXAONE_REVISION = "e9d7c4e8dcbbb5d0b559c41fddeb409dac152c53"
EXAONE_WEIGHTS = "exaone-finance-1.0.safetensors"
PATCH = 16


def load_chronos2(device, revision=REVISION):
    return Chronos2Pipeline.from_pretrained(REPO, revision=revision, device_map=device, dtype=torch.float32)


def random_chronos2(device, seed, config=None):
    config = config or AutoConfig.from_pretrained(REPO, revision=REVISION)
    torch.manual_seed(seed)
    return Chronos2Pipeline(Chronos2Model(config).to(device).eval())


def quantiles(pipe, contexts, horizon, batch=256):
    preds = pipe.predict(contexts, prediction_length=horizon, batch_size=batch)
    out = np.stack([p[0].numpy() for p in preds]).transpose(0, 2, 1)
    return out, list(pipe.quantiles)


def real_patches(ctx, n):
    x = np.full(n * PATCH, np.nan, dtype=np.float32)
    k = min(len(ctx), len(x))
    x[len(x) - k:] = ctx[len(ctx) - k:]
    return ~np.isnan(x.reshape(n, PATCH)).all(axis=1)


def embed(pipe, contexts, batch=256):
    embs, _ = pipe.embed(contexts, batch_size=batch)
    mean, last = [], []
    for e, c in zip(embs, contexts):
        t = e[0]
        real = torch.from_numpy(real_patches(c, len(t) - 2))
        keep = torch.cat([real, torch.ones(2, dtype=torch.bool)])
        mean.append(t[keep].mean(dim=0).numpy())
        last.append(t[len(real) - 1].numpy())
    return np.stack(mean), np.stack(last)


def load_exaone(device, revision=EXAONE_REVISION):
    from exaone_forecast.finance import EXAONEFinance, EXAONEFinanceConfig
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    kw = {"repo_id": EXAONE_REPO, "revision": revision, "local_files_only": True}
    cfg = Path(hf_hub_download(filename="config.json", **kw))
    model = EXAONEFinance(EXAONEFinanceConfig.from_pretrained(str(cfg.parent)))
    model.load_state_dict(load_file(hf_hub_download(filename=EXAONE_WEIGHTS, **kw)), strict=True)
    return model.to(device).eval()


def exaone_levels(model):
    return [round(float(q), 4) for q in model.quantiles.tolist()]


@torch.no_grad()
def exaone_batch(model, contexts, n_patches, grab):
    w = max(len(c) for c in contexts)
    x = np.full((len(contexts), w), np.nan, dtype=np.float32)
    for i, c in enumerate(contexts):
        x[i, w - len(c):] = c
    x = torch.from_numpy(x).to(model.device)
    got = []
    hook = model.encoder.block[-1].register_forward_pre_hook(lambda m, a: got.append(a[0].detach())) if grab else None
    try:
        q = model(context=x, num_output_patches=n_patches).quantile_preds
    finally:
        if hook is not None:
            hook.remove()
    if not grab:
        return q.cpu().numpy(), None, None
    h = got[0]
    real = model._prepare_patched_context(x)[1]
    keep = torch.cat([real, torch.ones(len(x), 1 + n_patches, dtype=torch.bool, device=x.device)], dim=1).unsqueeze(-1)
    mean = (h * keep).sum(dim=1) / keep.sum(dim=1)
    return q.cpu().numpy(), mean.cpu().numpy(), h[:, real.shape[1] - 1].cpu().numpy()


def exaone_quantiles(model, contexts, horizon, batch=256, hidden=False):
    n_patches = -(-horizon // PATCH)
    parts = [exaone_batch(model, contexts[i:i + batch], n_patches, hidden) for i in range(0, len(contexts), batch)]
    q = np.sort(np.concatenate([p[0] for p in parts])[..., :horizon].transpose(0, 2, 1), axis=-1)
    if not hidden:
        return q, exaone_levels(model)
    return q, exaone_levels(model), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])


def exaone_hidden(model, contexts, batch=256):
    parts = [exaone_batch(model, contexts[i:i + batch], 1, True) for i in range(0, len(contexts), batch)]
    return np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
