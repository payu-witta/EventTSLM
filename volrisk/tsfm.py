import numpy as np
import torch
from chronos import Chronos2Pipeline

REPO = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


def load_chronos2(device, revision=REVISION):
    return Chronos2Pipeline.from_pretrained(REPO, revision=revision, device_map=device, dtype=torch.float32)


def quantiles(pipe, contexts, horizon, batch=256):
    preds = pipe.predict(contexts, prediction_length=horizon, batch_size=batch)
    out = np.stack([p[0].numpy() for p in preds]).transpose(0, 2, 1)
    return out, list(pipe.quantiles)


def embed(pipe, contexts, batch=256):
    embs, _ = pipe.embed(contexts, batch_size=batch)
    return np.stack([e[0].mean(dim=0).numpy() for e in embs])
