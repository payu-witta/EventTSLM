import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from backbones import BACKBONES
from encoders import ENCODERS
from pipeline.evaluate import COMMON_LEVELS
from pipeline.eventtslm import EventTSLM, build
from pipeline.train import fit, pinball, predict

# the last two templates of each class are only used for test examples
UP = [
    "{c} reported record quarterly revenue of ${n} billion, beat analyst expectations and raised its full-year guidance.",
    "{c} delivered strong results with earnings per share up {p}% and announced a larger buyback program.",
    "{c} said demand accelerated across all segments, margins expanded and the outlook was increased.",
    "{c} posted better than expected profit, grew sales {p}% year over year and lifted its forecast.",
    "{c} exceeded its own targets, reported surging orders and expects continued growth next year.",
    "{c} announced revenue growth of {p}%, record operating income and an upgraded annual outlook.",
    "{c} reported blowout earnings, strong cash flow of ${n} billion and raised guidance for the year.",
    "{c} beat estimates on every line, with sales up {p}% and a higher profit forecast."
]
DOWN = [
    "{c} reported a quarterly loss of ${n} billion, missed analyst expectations and cut its full-year guidance.",
    "{c} delivered weak results with earnings per share down {p}% and suspended its buyback program.",
    "{c} said demand deteriorated across all segments, margins contracted and the outlook was lowered.",
    "{c} posted worse than expected profit, saw sales fall {p}% year over year and reduced its forecast.",
    "{c} fell short of its own targets, reported collapsing orders and expects further declines next year.",
    "{c} announced a revenue decline of {p}%, an operating loss and a downgraded annual outlook.",
    "{c} reported disappointing earnings, negative cash flow of ${n} billion and withdrew guidance for the year.",
    "{c} missed estimates on every line, with sales down {p}% and a lower profit forecast."
]
NAMES = ["Acme Corp", "Globex", "Initech", "Umbrella Inc", "Stark Industries", "Wayne Enterprises", "Hooli", "Soylent Co", "Vandelay Industries", "Wonka Holdings"]

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "pilot_continued.yaml"))
ap.add_argument("--out", default=str(root / "runs" / "pilot_continued" / "synthetic"))
ap.add_argument("--device", default="cuda")
ap.add_argument("--drift", type=float, default=0.005, help="daily log drift after the origin, sign set by the text")
args = ap.parse_args()

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
cfg = yaml.safe_load(open(args.config))
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
t0 = time.time()


def make(n, held_out):
    sign = rng.choice([-1, 1], n)
    k = rng.integers(6, 8, n) if held_out else rng.integers(0, 6, n)
    text = [(UP if s > 0 else DOWN)[j].format(c=rng.choice(NAMES), n=rng.integers(1, 90), p=rng.integers(2, 40)) for s, j in zip(sign, k)]
    # independent noisy histories, the future drift is set only by the text
    steps = rng.normal(0, 0.01, (n, 280))
    steps[:, 260:] += args.drift * sign[:, None]
    path = 100 * np.exp(np.cumsum(steps, axis=1))
    return path[:, :260].astype(np.float32), path[:, 260:].astype(np.float32), sign, text


parts = [make(1024, False), make(256, False), make(512, True)]
ctx = np.concatenate([p[0] for p in parts])
tgt = np.concatenate([p[1] for p in parts])
sign = np.concatenate([p[2] for p in parts])
texts = sum([p[3] for p in parts], [])
n = np.cumsum([0] + [len(p[0]) for p in parts])
tr, va, te = [torch.arange(n[i], n[i + 1], device=args.device) for i in range(3)]

z, _, _ = build(ENCODERS, cfg["encoder"], device=args.device).encode(texts)
dev = args.device
bb = build(BACKBONES, cfg["backbone"], device=dev)
model = EventTSLM(bb, cfg["fusion"], z.shape[1], 4)
sel = [int(np.flatnonzero(np.isclose(bb.levels, t))[0]) for t in COMMON_LEVELS]
taus = torch.tensor(COMMON_LEVELS, dtype=torch.float32, device=dev)
ctx_t, tgt_t = torch.tensor(ctx, device=dev), torch.tensor(tgt, device=dev)
y0 = ctx_t[:, -1]
cache = {}
for i in range(0, len(ctx), 256):
    for k, v in bb.prefix(ctx_t[i:i + 256], 20).items():
        cache.setdefault(k, []).append(v)
cache = {k: torch.cat(v) for k, v in cache.items()}
zt = torch.tensor(z, device=dev)
u = torch.zeros(len(ctx), 4, device=dev)
true = {h: tgt[:, h - 1] / ctx[:, -1] - 1 for h in cfg["horizons"]}
sc = torch.tensor([np.abs(true[h][tr.cpu().numpy()]).mean() for h in cfg["horizons"]], dtype=torch.float32, device=dev)

res = {"drift": args.drift, "n": {"train": len(tr), "val": len(va), "test": len(te)}, "held_out_test_templates": True}
for name, zz in [("native", None), ("no_text", torch.zeros_like(zt)), ("text", zt)]:
    if zz is None:
        model.reset(0)
        q = predict(model, cache, zt, u, te, 20)
        hist, ep = None, 0
    else:
        hist, ep = fit(model, cache, zz, u, y0, tgt_t, tr, va, sel, taus, cfg["horizons"], sc, cfg, 0)
        q = predict(model, cache, zz, u, te, 20)
    p = pinball(q, y0[te], tgt_t[te], sel, taus, cfg["horizons"]).mean(dim=0).tolist()
    med = (q.sort(dim=1).values[:, int(np.flatnonzero(np.isclose(bb.levels, 0.5))[0]), 4] / y0[te] - 1).cpu().numpy()
    s = sign[te.cpu().numpy()]
    res[name] = {"pinball5": p[0], "pinball20": p[1], "sign_acc5": float((np.sign(med) == s).mean()), "median_ret5_up": float(med[s > 0].mean()), "median_ret5_down": float(med[s < 0].mean()), "selected_epoch": ep, "val_history": None if hist is None else [h["val"][0] for h in hist]}
    print(name, {k: v for k, v in res[name].items() if k != "val_history"})
res["text_vs_no_text_pinball5_rel"] = res["text"]["pinball5"] / res["no_text"]["pinball5"] - 1
res["pass"] = res["text_vs_no_text_pinball5_rel"] < -0.2 and res["text"]["sign_acc5"] > 0.8
res["seconds"] = time.time() - t0
(out / "result.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: res[k] for k in ["text_vs_no_text_pinball5_rel", "pass", "seconds"]}))
