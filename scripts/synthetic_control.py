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
from pipeline.train import conditioning, fit, pinball, predict, rows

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
# neutral release boilerplate for the cross attention control; the last HELD are only used for test examples
FILLER = [
    "This press release contains forward-looking statements within the meaning of the Private Securities Litigation Reform Act of 1995.",
    "Actual results may differ materially from those expressed in any forward-looking statement made by {c}.",
    "{c} undertakes no obligation to update any forward-looking statement, except as required by law.",
    "{c} will host a conference call for investors and analysts at 5:00 p.m. Eastern Time today.",
    "A live webcast of the call will be available on the investor relations section of the {c} website.",
    "A replay of the conference call will be available for two weeks after the event.",
    "Participants may join the call by telephone using the dial-in numbers posted on the company website.",
    "This release includes certain financial measures that are not prepared in accordance with GAAP.",
    "A reconciliation of each non-GAAP measure to the most directly comparable GAAP measure is included in the tables below.",
    "Management uses these non-GAAP measures internally to evaluate operating performance and allocate resources.",
    "Non-GAAP measures should be considered in addition to, and not as a substitute for, results prepared under GAAP.",
    "{c} is a diversified company that designs, manufactures and sells products to customers in more than 100 countries.",
    "{c} employs approximately 40,000 people and is headquartered in the United States.",
    "For more information about {c}, please visit the company website.",
    "Investor contact: {c} Investor Relations, investor.relations@example.com.",
    "Media inquiries should be directed to the {c} corporate communications office.",
    "Risk factors that could affect future results are described in the most recent annual report on Form 10-K filed by {c}.",
    "Statements in this release speak only as of the date on which they are made.",
    "The conference call will be accessible by audio webcast, and the presentation slides will be posted beforehand.",
    "Analysts who wish to ask questions should register for the call at least fifteen minutes before it begins.",
    "Certain amounts in prior periods have been reclassified to conform to the current period presentation.",
    "Adjusted figures exclude restructuring charges, acquisition related costs and amortization of intangible assets.",
    "Founded more than fifty years ago, {c} serves industrial, commercial and consumer markets worldwide.",
    "Shareholders may request printed copies of the quarterly report from the {c} corporate secretary."
]
HELD = 8

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "pilot_continued.yaml"))
ap.add_argument("--out", help="default runs/pilot_continued/synthetic, or runs/xattn/synthetic for cross attention")
ap.add_argument("--device", default="cuda")
ap.add_argument("--drift", type=float, default=0.005, help="daily log drift after the origin, sign set by the text")
ap.add_argument("--sizes", type=int, nargs=3, default=[1024, 256, 512], help="train, val and test examples")
ap.add_argument("--epochs", type=int, help="override the config's epochs")
args = ap.parse_args()

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
cfg = yaml.safe_load(open(args.config))
if args.epochs is not None:
    cfg["epochs"] = args.epochs
xattn = cfg["fusion"]["name"] == "cross_attention"
out = Path(args.out or root / "runs" / ("xattn" if xattn else "pilot_continued") / "synthetic")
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


parts = [make(args.sizes[0], False), make(args.sizes[1], False), make(args.sizes[2], True)]
ctx = np.concatenate([p[0] for p in parts])
tgt = np.concatenate([p[1] for p in parts])
sign = np.concatenate([p[2] for p in parts])
texts = sum([p[3] for p in parts], [])
n = np.cumsum([0] + [len(p[0]) for p in parts])
tr, va, te = [torch.arange(n[i], n[i + 1], device=args.device) for i in range(3)]

enc = build(ENCODERS, cfg["encoder"], device=args.device)
if xattn:
    # its own stream, so the signal texts and price paths match the FiLM control draw for draw
    frng = np.random.default_rng(1)
    hi = min(32, cfg["fusion"].get("max_chunks") or 32)
    L = frng.integers(min(8, hi), hi + 1, len(texts))
    pos = frng.integers(0, L)
    seqs = []
    for i, (t, l, p) in enumerate(zip(texts, L, pos)):
        c = next(c for c in NAMES if t.startswith(c))
        pool = FILLER[-HELD:] if i >= n[2] else FILLER[:-HELD]
        f = [pool[j].format(c=c) for j in frng.integers(0, len(pool), l - 1)]
        seqs.append(f[:p] + [t] + f[p:])
    uniq = sorted(set(sum(seqs, [])))
    # one sentence is one chunk, so the pooled vector is the chunk vector
    z, _, _ = enc.encode(uniq)
    at = {s: i for i, s in enumerate(uniq)}
    ids = np.zeros((len(texts), L.max()), int)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = [at[x] for x in s]
    keep = np.arange(L.max()) < L[:, None]
else:
    z, _, _ = enc.encode(texts)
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
if xattn:
    zc = torch.tensor(z[ids] * keep[..., None], device=dev)
    tm = torch.tensor(keep, device=dev)
    zp = zc.sum(1)
    zp = zp / zp.norm(dim=1, keepdim=True)
    text = conditioning("text", zc, tm)
    runs = [("native", *text), ("no_text", *conditioning("meta", zc, tm)), ("pooled", zp, None), ("text", *text)]
    res["chunks"] = {"min": int(L.min()), "max": int(L.max()), "fillers": len(FILLER), "held_out_test_fillers": HELD}
else:
    runs = [("native", zt, None), ("no_text", torch.zeros_like(zt), None), ("text", zt, None)]
for name, zz, kw in runs:
    if name == "native":
        model.reset(0)
        hist, ep = None, 0
    else:
        hist, ep = fit(model, cache, zz, u, y0, tgt_t, tr, va, sel, taus, cfg["horizons"], sc, cfg, 0, extra=kw)
    q = predict(model, cache, zz, u, te, 20, extra=kw)
    p = pinball(q, y0[te], tgt_t[te], sel, taus, cfg["horizons"]).mean(dim=0).tolist()
    med = (q.sort(dim=1).values[:, int(np.flatnonzero(np.isclose(bb.levels, 0.5))[0]), 4] / y0[te] - 1).cpu().numpy()
    s = sign[te.cpu().numpy()]
    res[name] = {"pinball5": p[0], "pinball20": p[1], "sign_acc5": float((np.sign(med) == s).mean()), "median_ret5_up": float(med[s > 0].mean()), "median_ret5_down": float(med[s < 0].mean()), "selected_epoch": ep, "val_history": None if hist is None else [h["val"][0] for h in hist]}
    if xattn:
        res[name] |= {"gate_sigmoid": torch.sigmoid(model.fusion.gate).item(), "out_weight_norm": model.fusion.out.weight.norm().item()}
    if xattn and name == "text":
        sig, top, meta = [], [], []
        with torch.no_grad():
            for i in range(0, len(te), 256):
                b = te[i:i + 256]
                zb, kb = rows(zz, kw, b)
                m = cache["tokens"][b]
                _, w = model.fusion(cache["h"][b], zb, u[b], m[..., None], diagnostics=True, **kb)
                # mean over heads and the query positions the fusion edits; column 0 is the metadata token
                w = ((w.mean(1) * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu().numpy()
                meta.append(w[:, 0])
                w, j = w[:, 1:], pos[b.cpu().numpy()]
                sig.append(w[np.arange(len(w)), j])
                top.append(w.argmax(1) == j)
        res[name] |= {"attn_signal": float(np.concatenate(sig).mean()), "attn_uniform": float((1 / (1 + L[te.cpu().numpy()])).mean()), "attn_signal_top": float(np.concatenate(top).mean()), "attn_meta": float(np.concatenate(meta).mean())}
    print(name, {k: v for k, v in res[name].items() if k != "val_history"})
res["text_vs_no_text_pinball5_rel"] = res["text"]["pinball5"] / res["no_text"]["pinball5"] - 1
res["pass"] = res["text_vs_no_text_pinball5_rel"] < -0.2 and res["text"]["sign_acc5"] > 0.8
keys = ["text_vs_no_text_pinball5_rel", "pass"]
if xattn:
    res["text_vs_pooled_pinball5_rel"] = res["text"]["pinball5"] / res["pooled"]["pinball5"] - 1
    res["text_beats_pooled"] = res["text"]["pinball5"] < res["pooled"]["pinball5"]
    keys += ["text_vs_pooled_pinball5_rel", "text_beats_pooled"]
res["seconds"] = time.time() - t0
(out / "result.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: res[k] for k in keys + ["seconds"]}))
