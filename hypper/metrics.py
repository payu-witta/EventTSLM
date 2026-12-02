import numpy as np


def batch_mean(x, bs=10):
    return float(np.mean([x[i:i + bs].mean() for i in range(0, len(x), bs)]))


def score(pred, target, bs):
    d = pred.astype(np.float64) - target.astype(np.float64)
    return {"mse_batch_mean": batch_mean(d ** 2, bs), "mae_batch_mean": batch_mean(np.abs(d), bs), "mse_example_mean": float((d ** 2).mean()), "mae_example_mean": float(np.abs(d).mean()), "n": len(d), "n_batches": len(range(0, len(d), bs))}
