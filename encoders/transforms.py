import numpy as np


def fit_projection(x, k):
    mu = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    z = (x - mu) @ vt[:k].T
    return {"mean": mu, "components": vt[:k], "scale": z.std(axis=0) + 1e-8}


def project(x, proj):
    return ((x - proj["mean"]) @ proj["components"].T) / proj["scale"]


def pool(x, groups):
    z = np.stack([x[i].mean(axis=0) for i in groups])
    return (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)
