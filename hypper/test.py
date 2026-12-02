import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from hypper.data import make_loader
from hypper.metrics import score
from hypper.model import test
from hypper.runtime import add_args, env_info, setup


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate a HYPPER checkpoint.")
    add_args(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=("train", "test", "vali"), default="test")
    p.add_argument("--out", help="Directory for per-example forecasts and scores.")
    p.add_argument("--limit", type=int, help="Score only the first N examples.")
    p.add_argument("--text-perm", choices=("all", "type"), help="Swap texts between all examples or within event type.")
    p.add_argument("--perm-seed", type=int, default=0)
    args = p.parse_args()

    data, model = setup(args)
    model.load(args.checkpoint)
    subset = getattr(data, f"{args.split}_set")
    loader = getattr(data, f"{args.split}_loader")
    if args.limit:
        subset, loader = make_loader(subset.rows[:args.limit], args.batch_size)
    rows = subset.rows
    src = np.arange(len(rows))
    types = np.array([r[3] for r in rows])
    if args.text_perm:
        rng = np.random.default_rng(args.perm_seed)
        groups = [np.arange(len(rows))] if args.text_perm == "all" else [np.flatnonzero(types == t) for t in np.unique(types)]
        for g in groups:
            swapped = rng.permutation(g)
            while (swapped == g).any():
                swapped = rng.permutation(g)
            src[g] = swapped
        subset, loader = make_loader([[rows[j][0]] + r[1:] for r, j in zip(rows, src)], args.batch_size)

    preds = []
    model.register_forward_hook(lambda m, inputs, output: preds.append(output.detach().cpu().numpy()))
    start = time.time()
    combined, mse, mae = test(model, loader)
    secs = time.time() - start
    print(f"Evaluation results: Combined={combined}, MSE={mse}, MAE={mae}")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        pred = np.concatenate(preds, axis=0)
        ids = np.array([r[0] for r in rows])
        seq_raw, target_raw, seq, target = (np.stack([r[k].numpy().T for r in rows]) for k in (1, 2, 4, 5))
        np.savez(out / "pred.npz", ids=ids, text_ids=ids[src], event_type=types, pred_scaled=pred, target_scaled=target, seq_scaled=seq, target_raw=target_raw, seq_raw=seq_raw, scaler_mean=data.scaler.mean_, scaler_scale=data.scaler.scale_)

        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
        meta = {"upstream_mse": mse, "upstream_mae": mae, "upstream_combined": combined, "n": len(rows), "n_batches": len(loader), "pred_dtype": str(pred.dtype), "target_dtype": str(target.dtype), "n_train": len(data.train_set), "n_test": len(data.test_set), "n_vali": len(data.vali_set), "eval_seconds": round(secs, 1), "peak_gpu_mib": round(peak, 1), "checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": sha256(args.checkpoint), "pred_npz_sha256": sha256(out / "pred.npz"), "args": vars(args), **env_info()}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))

        res = {"model": score(pred, target, args.batch_size)}
        res["persistence_last_bar"] = score(np.repeat(seq[:, :, -1:], target.shape[2], axis=2), target, args.batch_size)
        res["upstream_mse"] = mse
        res["upstream_mae"] = mae
        res["abs_diff_mse_vs_upstream"] = abs(res["model"]["mse_batch_mean"] - mse)
        res["abs_diff_mae_vs_upstream"] = abs(res["model"]["mae_batch_mean"] - mae)
        res["shapes"] = {"pred": list(pred.shape), "target": list(target.shape), "seq": list(seq.shape)}
        res["by_event_type"] = {}
        for t in sorted(set(types.tolist())):
            d = pred[types == t].astype(np.float64) - target[types == t].astype(np.float64)
            res["by_event_type"][t] = {"n": len(d), "mse_example_mean": float((d ** 2).mean())}
        (out / "recomputed.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
