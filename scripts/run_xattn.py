import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from backbones import BACKBONES
from backbones.naive import Persistence
from pipeline.data import sessions
from pipeline.earnings import standardize
from pipeline.evaluate import COMMON_LEVELS, calendar_bootstrap, interval_stats, losses
from pipeline.eventtslm import EventTSLM, build, mask
from pipeline.train import conditioning, fit, pinball, predict, rows, take, to_numpy, weights_sha

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "xattn.yaml"))
ap.add_argument("--out", default=str(root / "runs" / "xattn"))
ap.add_argument("--cohort", help="cohort directory, default <out>/cohort")
ap.add_argument("--device", default="cuda")
ap.add_argument("--smoke", type=int, default=0, help="first n examples per split, 2 epochs, one seed, written to <out>/smoke")
ap.add_argument("--score-test", action="store_true", help="lock the protocol and score the test split; without it the run stops after validation")
ap.add_argument("--lock-only", action="store_true", help="write the protocol lock from the existing adapters, then stop before any test computation; never trains")
ap.add_argument("--revision", default="", help="reason for evaluating under a protocol that differs from the locked one")
ap.add_argument("--film-ref", default=str(root / "runs" / "pilot_continued" / "losses.parquet"), help="FiLM test losses, read only, shown as historical references")
args = ap.parse_args()

t_start = time.time()
# cudnn convs default to tf32, which is not float32 and makes forecasts depend on batch shape
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
cfg = yaml.safe_load(open(args.config))
bname, cname = cfg["backbone"]["name"], cfg["comparator"]["name"]
VARIANTS = {"meta": "cross attention over the metadata token alone, every text chunk masked", "text": "cross attention over the metadata token and the example's own chunks", "mismatch": f"cross attention over the recipient's metadata token and a causal donor's chunks with the donor's mask (map donor_{cfg['donor_seed']})", "text_only": "cross attention over the example's own chunks with the metadata token masked (secondary ablation)"}
PRIMARY = [("text", "meta"), ("text", "mismatch"), ("text", bname)]
SECONDARY = [("text", "text_only"), ("text_only", bname), ("meta", bname)]
# chunk positions are 1-indexed in the bin names
BINS = {"1": (0, 1), "2-4": (1, 4), "5-16": (4, 16), "17-64": (16, 64)}
cohort = Path(args.cohort or Path(args.out) / "cohort")
out = Path(args.out) / "smoke" if args.smoke else Path(args.out)
if args.smoke:
    cfg |= {"epochs": 2, "seeds": cfg["seeds"][:1], "resamples": 200}
(out / "adapters").mkdir(parents=True, exist_ok=True)


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def md(df):
    fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
ex = pd.read_parquet(cohort / "examples.parquet")
arr = np.load(cohort / "arrays.npz")
ch = np.load(cohort / "chunks.npz")
x, cm, tot = ch["x"], ch["mask"], ch["total"]
split = ex["split"].to_numpy()
idx = {s: np.flatnonzero(ex["has_donor"].to_numpy() & (split == s)) for s in cfg["splits"]}
if args.smoke:
    idx = {s: i[:args.smoke] for s, i in idx.items()}
hz = cfg["horizons"]
H = max(hz)
dev = args.device
cap = x.shape[1]

checks = {"chunk_ids_match": len(ch["id"]) == len(ex) and bool((ch["id"].astype(str) == ex["id"].to_numpy().astype(str)).all()), "chunk_mask_packed_front": bool((cm[:, 1:] <= cm[:, :-1]).all()), "chunk_total_consistent": bool((cm.sum(1) == np.minimum(tot, cap)).all()), "chunk_cap_within_fusion": cap <= cfg["fusion"]["max_chunks"], "chunk_dim": int(x.shape[-1])}
assert checks["chunk_ids_match"] and checks["chunk_mask_packed_front"] and checks["chunk_total_consistent"] and checks["chunk_cap_within_fusion"], checks


def trunc(i):
    k = cm[i].sum(1)
    return {"examples": len(i), "truncated": int((tot[i] > cap).sum()), "truncated_share": float((tot[i] > cap).mean()), "discarded_chunks": int(np.maximum(tot[i] - cap, 0).sum()), "without_chunks": int((k == 0).sum()), "kept_median": float(np.median(k)), "kept_min": int(k.min()), "total_max": int(tot[i].max())}


ctx, tgt = arr["context"], arr["target"]
u, ustats = standardize(arr["u"], idx["train"])
tr = idx["train"]
scales = [float(np.abs(tgt[tr, h - 1] / ctx[tr, -1] - 1).mean()) for h in hz]
prep = {"metadata": ["log1p(filings)", "log1p(minutes from latest availability to origin close)", "exhibit share", "log1p(clean content tokens)"], "metadata_mean": ustats["mean"], "metadata_std": ustats["std"], "loss_scales": dict(zip(map(str, hz), scales)), "fit_on": f"{len(idx['train'])} training examples"}
print(f"examples train {len(idx['train'])} val {len(idx['val'])} test {len(idx['test'])}, chunks {cap} x {x.shape[-1]}, loss scales {prep['loss_scales']}")

T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
ctx_t, tgt_t, u_t, x_t, tm_t = T(ctx), T(tgt), T(u), T(x), T(cm, torch.bool)
y0 = ctx_t[:, -1]
ix = {s: T(i, torch.long) for s, i in idx.items()}
donor = lambda s: T(np.maximum(ex[f"donor_{s}"].to_numpy(), 0), torch.long)
# metadata always stays with the recipient; mismatch moves the donor's chunks and mask together
inputs = {v: conditioning(v, x_t, tm_t, donor(cfg["donor_seed"]) if v == "mismatch" else None) for v in VARIANTS}

bb = build(BACKBONES, cfg["backbone"], device=dev)
model = EventTSLM(bb, cfg["fusion"], x.shape[-1], u.shape[1])
levels = bb.levels
sel = [int(np.flatnonzero(np.isclose(levels, t))[0]) for t in COMMON_LEVELS]
taus = T(COMMON_LEVELS)
sc = T(scales)


@torch.no_grad()
def native(r):
    return torch.cat([bb.forward(ctx_t[r[i:i + 256]], H) for i in range(0, len(r), 256)])


cache = {}


def fill(r):
    for i in range(0, len(r), 256):
        b = r[i:i + 256]
        for k, a in bb.prefix(ctx_t[b], H).items():
            if k not in cache:
                cache[k] = torch.zeros((len(ctx),) + a.shape[1:], device=dev)
            cache[k][b] = a


t = time.time()
# each split is cached in its own batches, so train and val activations are the same whether or not test is scored later
fill(ix["train"])
fill(ix["val"])
prefix_s = time.time() - t

checks["token_mask_all_valid"] = bool((cache["tokens"][torch.cat([ix["train"], ix["val"]])] == 1).all())
base_sha = weights_sha(bb.model)
rel = lambda a, b: float(((a - b).abs() / b.abs()).max())
model.reset(0)
b = ix["val"][:256]
nat = native(b)
for v, (z, ext) in inputs.items():
    zb, kw = rows(z, ext, b)
    with torch.no_grad():
        checks[f"identity_same_batch_exact_{v}"] = torch.equal(model.forward(ctx_t[b], zb, u_t[b], torch.ones(len(b), device=dev), H, **kw), nat)
    checks[f"identity_cached_max_rel_diff_{v}"] = rel(predict(model, cache, z, u_t, b, H, extra=ext), nat)
before = {k: a.clone() for k, a in model.fusion.state_dict().items()}
opt = torch.optim.AdamW(model.fusion.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
z, ext = inputs["text"]
grads = []
for _ in range(2):
    b = ix["train"][:cfg["batch"]]
    zb, kw = rows(z, ext, b)
    q = model.tail(take(cache, b), zb, u_t[b], torch.ones(len(b), device=dev), H, **kw)
    loss = (pinball(q, y0[b], tgt_t[b], sel, taus, hz) / sc).mean()
    opt.zero_grad()
    loss.backward()
    grads.append({k: float(p.grad.abs().max()) for k, p in model.fusion.named_parameters()})
    assert all(np.isfinite(list(grads[-1].values())))
    opt.step()
checks["grad_abs_max_step1"] = grads[0]
checks["grad_abs_max_step2"] = grads[1]
# the output layer starts at zero, so on the first step nothing upstream of it can get a gradient
checks["grad_step1_only_out"] = all((g > 0) == k.startswith("out.") for k, g in grads[0].items())
checks["grad_step2_all_nonzero"] = all(g > 0 for g in grads[1].values())
checks["fusion_max_abs_change_after_2_steps"] = max((a - before[k]).abs().max().item() for k, a in model.fusion.state_dict().items())
checks["frozen_unchanged_after_steps"] = weights_sha(bb.model) == base_sha
checks["frozen_params"] = sum(p.numel() for p in bb.model.parameters())
checks["trainable_params"] = sum(p.numel() for p in model.fusion.parameters())
checks["frozen_requires_grad"] = sum(p.requires_grad for p in bb.model.parameters())
checks["base_training_mode_modules"] = sum(m.training for m in bb.model.modules())
print("checks", json.dumps(checks))
# the cache was built in other batch shapes, so only float32 roundoff is allowed there
assert checks["token_mask_all_valid"] and all(checks[f"identity_same_batch_exact_{v}"] and checks[f"identity_cached_max_rel_diff_{v}"] < 1e-5 for v in VARIANTS)
assert checks["grad_step1_only_out"] and checks["grad_step2_all_nonzero"] and checks["frozen_unchanged_after_steps"] and checks["frozen_requires_grad"] == 0 and checks["base_training_mode_modules"] == 0

cohort_sha = {f: file_sha(cohort / f) for f in ["examples.parquet", "arrays.npz", "chunks.npz"]}
train_keys = ["lr", "weight_decay", "clip", "batch", "epochs", "patience", "donor_seed"]
fits, hists, states, hist_of = [], [], {}, {}
for v in VARIANTS:
    z, ext = inputs[v]
    for s in cfg["seeds"]:
        k = f"{v}_s{s}"
        f = out / "adapters" / f"{k}.pt"
        key = digest(cohort_sha, {c: cfg[c] for c in train_keys}, cfg["backbone"], cfg["fusion"], prep, v, s, [len(i) for i in idx.values()])
        ck = torch.load(f, weights_only=False) if f.exists() else None
        reused = ck is not None and ck["key"] == key
        if not reused and args.lock_only:
            raise SystemExit(f"{f} is missing or was trained under other settings; --lock-only never trains")
        if not reused:
            t = time.time()
            hist, ep = fit(model, cache, z, u_t, y0, tgt_t, ix["train"], ix["val"], sel, taus, hz, sc, cfg, s, extra=ext)
            ck = {"name": model.name, "variant": v, "seed": s, "key": key, "fusion": {n: a.cpu() for n, a in model.fusion.state_dict().items()}, "fusion_config": cfg["fusion"], "dims": model.dims, "backbone": cfg["backbone"], "encoder": cfg["encoder"], "preprocessing": prep, "selected_epoch": ep, "history": hist, "seconds": time.time() - t, "config": cfg}
            torch.save(ck, f)
        states[k] = ck["fusion"]
        h = ck["history"]
        hist_of[k] = (h, ck["selected_epoch"])
        hists += [{"model": k, "epoch": r["epoch"], "train": r["train"], "val_pinball5": r["val"][0], "val_pinball20": r["val"][1]} for r in h]
        fits.append({"model": k, "selected_epoch": ck["selected_epoch"], "epochs_run": h[-1]["epoch"], "val_pinball5_epoch0": h[0]["val"][0], "val_pinball20_epoch0": h[0]["val"][1], "val_pinball5": h[ck["selected_epoch"]]["val"][0], "val_pinball20": h[ck["selected_epoch"]]["val"][1], "seconds": ck["seconds"], "reused": reused})
        print(fits[-1])
fits = pd.DataFrame(fits)
checks["frozen_unchanged_after_training"] = weights_sha(bb.model) == base_sha
assert checks["frozen_unchanged_after_training"]

s0 = cfg["seeds"][0]
model.fusion.load_state_dict(states[f"text_s{s0}"])
b = ix["val"][:64]
nat = native(b)
z, ext = inputs["text"]
zb, kw = rows(z, ext, b)
# real chunk tokens are still passed, every key is just masked out
off = {"text_mask": torch.zeros_like(kw["text_mask"]), "meta_mask": torch.zeros_like(kw["meta_mask"])}
with torch.no_grad():
    full = model.forward(ctx_t[b], zb, u_t[b], torch.ones(len(b), device=dev), H, **kw)
    checks["trained_event_off_same_batch_exact"] = torch.equal(model.forward(ctx_t[b], zb, u_t[b], torch.zeros(len(b), device=dev), H, **kw), nat)
    checks["trained_all_masked_same_batch_exact"] = torch.equal(model.forward(ctx_t[b], zb, u_t[b], torch.ones(len(b), device=dev), H, **off), nat)
checks["trained_cached_vs_uncached_max_rel_diff"] = rel(predict(model, cache, z, u_t, b, H, extra=ext), full)
checks["trained_event_off_cached_max_rel_diff"] = rel(predict(model, cache, z, u_t, b, H, event=torch.zeros(len(ctx), device=dev), extra=ext), nat)
checks["trained_all_masked_cached_max_rel_diff"] = rel(predict(model, cache, z, u_t, b, H, extra={"text_mask": torch.zeros_like(tm_t), "meta_mask": torch.zeros(len(ctx), dtype=torch.bool, device=dev)}), nat)
checks["trained_event_on_vs_native_max_rel_diff"] = rel(full, nat)
model.fusion.load_state_dict(states[f"meta_s{s0}"])
zb, kw = rows(*inputs["meta"], b)
with torch.no_grad():
    checks["trained_meta_only_vs_native_max_rel_diff"] = rel(model.forward(ctx_t[b], zb, u_t[b], torch.ones(len(b), device=dev), H, **kw), nat)
print("trained checks", {k: v for k, v in checks.items() if k.startswith("trained")})
assert checks["trained_event_off_same_batch_exact"] and checks["trained_all_masked_same_batch_exact"] and checks["trained_cached_vs_uncached_max_rel_diff"] < 1e-5 and checks["trained_event_off_cached_max_rel_diff"] < 1e-5 and checks["trained_all_masked_cached_max_rel_diff"] < 1e-5
# with metadata present a row without text is no longer native once trained
assert checks["trained_meta_only_vs_native_max_rel_diff"] > 0
fits.to_csv(out / "fits.csv", index=False)
pd.DataFrame(hists).to_csv(out / "histories.csv", index=False)
(out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")

va, vn = ix["val"], idx["val"]
wv = {"context": ctx[vn], "target": tgt[vn], "ticker": ex["ticker"].to_numpy()[vn], "origin": ex["origin"].to_numpy()[vn]}


def vloss(z, ext):
    q = to_numpy(predict(model, cache, z, u_t, va, H, extra=ext))
    return losses(wv, levels, np.sort(q, axis=-1), hz)


@torch.no_grad()
def attention(z, ext):
    acc = {"entropy_norm": 0.0, "meta_weight": 0.0, "meta_uniform": 0.0} | {f"{p}_{k}": 0.0 for k in BINS for p in ("mass", "uniform")}
    n_ent = 0
    for i in range(0, len(va), 256):
        b = va[i:i + 256]
        zb, kw = rows(z, ext, b)
        st = take(cache, b)
        _, w = model.fusion(st["h"], zb, u_t[b], mask(st["tokens"], torch.ones(len(b), device=dev)), diagnostics=True, **kw)
        keep = torch.cat([kw["meta_mask"][:, None], kw["text_mask"]], 1).float()
        n = keep.sum(1)
        # entropy over the attended tokens only; a row with one token has no spread to normalize
        ok = n > 1
        ent = -torch.special.xlogy(w, w).sum(-1) / n.log()[:, None, None]
        acc["entropy_norm"] += float(ent[ok].sum())
        n_ent += int(ok.sum()) * w.shape[1] * w.shape[2]
        wr, ur = w.mean((1, 2)), keep / n.clamp(min=1)[:, None]
        acc["meta_weight"] += float(wr[:, 0].sum())
        acc["meta_uniform"] += float(ur[:, 0].sum())
        for k, (lo, hi) in BINS.items():
            acc[f"mass_{k}"] += float(wr[:, 1 + lo:1 + hi].sum())
            acc[f"uniform_{k}"] += float(ur[:, 1 + lo:1 + hi].sum())
    res = {k: a / len(va) for k, a in acc.items()}
    res["entropy_norm"] = acc["entropy_norm"] / n_ent if n_ent else float("nan")
    return res


t = time.time()
VL = {bname: losses(wv, levels, np.sort(to_numpy(native(va)), axis=-1), hz)}
pin = lambda d, h: float(d.loc[d.h == h, "pinball"].mean())
diag = []
for k, st in states.items():
    v, s = k.rsplit("_s", 1)
    model.fusion.load_state_dict(st)
    VL[k] = vloss(*inputs[v])
    hs, ep = hist_of[k]
    r = {"model": k, "variant": v, "seed": int(s), "selected_epoch": ep, "val_pinball5_epoch0": hs[0]["val"][0], "val_pinball20_epoch0": hs[0]["val"][1], "val_pinball5": hs[ep]["val"][0], "val_pinball20": hs[ep]["val"][1], "val_pinball5_eval": pin(VL[k], 5), "val_pinball20_eval": pin(VL[k], 20), "gate": torch.sigmoid(st["gate"]).item()}
    r |= attention(*inputs[v])
    if v == "text":
        VL[f"{k}_masked"] = vloss(*inputs["meta"])
        r |= {f"val_pinball{h}_masked": pin(VL[f"{k}_masked"], h) for h in hz}
    diag.append(r)
for m in cfg["swap_seeds"]:
    zs, es = conditioning("mismatch", x_t, tm_t, donor(m))
    for r in diag:
        if r["variant"] == "text":
            model.fusion.load_state_dict(states[r["model"]])
            d = VL[f"{r['model']}_swap{m}"] = vloss(zs, es)
            r |= {f"val_pinball{h}_swap{m}": pin(d, h) for h in hz}
    del zs, es
diag = pd.DataFrame(diag)
diag.to_csv(out / "val_diagnostics.csv", index=False)

keys = ["ticker", "origin", "h"]
for v in VARIANTS:
    VL[v] = VL[f"{v}_s{s0}"][keys].assign(pinball=np.mean([VL[f"{v}_s{s}"]["pinball"].to_numpy() for s in cfg["seeds"]], axis=0))
vc = []
for a, b in [("text", "meta"), ("text", "mismatch"), ("text", bname), ("text", "text_only")]:
    for h in hz:
        da, db = VL[a][VL[a].h == h], VL[b][VL[b].h == h]
        assert (da["ticker"].to_numpy() == db["ticker"].to_numpy()).all() and (da["origin"].to_numpy() == db["origin"].to_numpy()).all()
        d = da["pinball"].to_numpy() - db["pinball"].to_numpy()
        vc.append({"a": a, "b": b, "h": h, "n": len(d), "diff": float(d.mean()), "rel_to_b": float(d.mean() / db["pinball"].mean()), "a_better_share": float((d < 0).mean())})
vc = pd.DataFrame(vc)
vc.to_csv(out / "val_contrasts.csv", index=False)
pd.concat([d[keys + ["pinball"]].assign(model=k) for k, d in VL.items()], ignore_index=True).to_parquet(out / "val_losses.parquet", index=False)
val_s = time.time() - t

commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
att = ["model", "gate", "entropy_norm", "meta_weight", "meta_uniform"] + [f"{p}_{k}" for k in BINS for p in ("mass", "uniform")]
sw = ["model", "val_pinball5_eval", "val_pinball5_masked"] + [f"val_pinball5_swap{m}" for m in cfg["swap_seeds"]] + ["val_pinball20_eval", "val_pinball20_masked"] + [f"val_pinball20_swap{m}" for m in cfg["swap_seeds"]]
tv = pd.DataFrame([{"split": s} | trunc(idx[s]) for s in ("train", "val")])
lines = [f"# {model.name} validation", "", f"Validation split only: {len(vn)} val examples, {len(idx['train'])} train, {wv['origin'].min().astype('datetime64[D]')} to {wv['origin'].max().astype('datetime64[D]')}. Chunks {cap} x {x.shape[-1]}. Commit {commit[:8]}{' (dirty)' if dirty else ''}. All built-in checks passed (checks.json).", ""]
lines += ["Fits. val_pinball at epoch 0 is the untouched EXAONE; the selected epoch has the lowest val h=5 pinball.", "", md(fits), ""]
lines += ["Gate and attention on val rows, averaged over rows, heads and queries. entropy_norm is entropy over the attended tokens divided by log(attended tokens), nan when every row attends to one token. mass_* is attention on chunk positions in that bin (1-indexed), uniform_* the share a uniform spread over the attended tokens would give.", "", md(diag[att]), ""]
lines += ["Text adapters on val: own text (eval), text masked (metadata token only), and each donor swap map. Scored with the evaluation losses, so eval can differ from the training history in float roundoff.", "", md(diag.loc[diag.variant == "text"].reindex(columns=sw)), ""]
lines += ["Seed-averaged per-example val contrasts, a - b in pinball (negative favors a). Mean differences only, no intervals; validation guides choices and is not evidence.", "", md(vc), ""]
lines += ["Chunk truncation on these rows.", "", md(tv), ""]
(out / "val_summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
if not (args.score_test or args.lock_only):
    print("stopped before the test split: no prefix cache, forecasts or losses were computed for test rows; review the validation outputs, then rerun with --score-test")
    raise SystemExit(0)

maps = ex[[c for c in ex.columns if c.startswith(("donor_", "gap_", "changed_"))]]
protocol = {
    "name": model.name,
    "label": "exploratory",
    "label_reason": "the 2022 to 2026 test split was already scored twice, in FiLM revisions 0 and 1 (runs/pilot_continued/evaluations.jsonl), so results here are exploratory and not independent confirmation",
    "question": "at the first eligible close after an earnings 8-K, does the example's own release text improve EXAONE beyond metadata-only cross attention, and does a donor's text remove that benefit",
    "cohort": {"files": cohort_sha | {"chunk_audit.json": file_sha(cohort / "chunk_audit.json")}, "audit": json.loads((cohort / "audit.json").read_text()) if (cohort / "audit.json").exists() else "no audit.json in this cohort; chunk_audit.json records the source files", "examples": {s: len(i) for s, i in idx.items()}, "rules": "non-amended 8-K with Item 2.02, one example per (ticker, first session whose official close is at or after availability), 260 complete closes ending at the origin, 20 complete closes after it, no forward fill, examples without an eligible donor excluded from every variant; examples.parquet and arrays.npz are meant to be byte copies of the FiLM cohort's files (compare the sha256 above)"},
    "text": {"encoder": cfg["encoder"], "min_chars": cfg["min_chars"], "dim": int(x.shape[-1]), "max_chunks": cap, "chunk_policy": f"the first {cap} chunks of each example in document order, filings of a multi-filing example concatenated in the cohort's documented order before the cap, the same cap for every text variant; absent chunks are masked, never zero tokens, and batch padding past the longest row is trimmed", "chunk_norm_mean": float(np.linalg.norm(x[cm], axis=1).mean()), "truncation": {s: trunc(i) for s, i in idx.items()}, "chunk_audit": json.loads((cohort / "chunk_audit.json").read_text())},
    "metadata_token": {"design": "the 4 standardized metadata features project to one learned key/value token in front of the chunk tokens; the queries are EXAONE's hidden states entering its last encoder block", "limitation": "metadata-only cross attention is not equivalent to metadata FiLM: with a single key/value token every query puts weight 1 on it, so the output is one shift shared by all positions, neither query selective nor a scaling; metadata can also act as a shortcut, so the success criterion is text-specific value beyond the meta variant", "swaps": "donor swaps move chunks and text mask together; the recipient's metadata, prices and targets stay fixed"},
    "variants": {"persistence": "zero change point forecast", bname: f"frozen native {bb.name}"} | VARIANTS,
    "fusion": {"name": model.name, "config": cfg["fusion"], "module": str(model.fusion), "site": model.fusion.site, "state_shape": list(cache["h"].shape[1:]), "trainable": checks["trainable_params"], "frozen": checks["frozen_params"]},
    "preprocessing": prep,
    "hyperparameters": {k: cfg[k] for k in train_keys + ["seeds"]},
    "objective": "equal-weight mean of h=5 and h=20 pinball on sorted quantiles at 0.1..0.9 in return units, each divided by its training mean absolute return",
    "selection": "per fit, the epoch (1..max) with the lowest validation h=5 pinball, earlier epoch wins ties; early stop after 5 epochs without improvement",
    "numerics": "float32 throughout with cudnn and matmul tf32 disabled, batch 16 without accumulation, frozen prefix activations cached per example in batches of 256 within each split",
    "choices": ["filings whose release is labeled EX-99 or another EX-99.x instead of EX-99.1 use that exhibit, as in the FiLM cohort", "donors are drawn from the split's cohort before the no-donor exclusion, so dropping a recipient never changes another recipient's donor set", "chunk vectors enter the adapter as stored in chunks.npz with no further scaling; only the 4 metadata features are standardized", "the output projection is zero at init, so every untrained variant is exactly native EXAONE; the gate starts at sigmoid(gate_init)", "epoch 0 (the untouched model) is not a selectable checkpoint", "the training loss sorts the 21 quantiles before picking 0.1..0.9, the same policy as evaluation; crossing rates are reported from the raw outputs"],
    "controls": {"donor_days": cfg["donor_days"], "donor_seed": cfg["donor_seed"], "swap_seeds": cfg["swap_seeds"], "maps_sha": hashlib.sha256(pd.util.hash_pandas_object(maps, index=False).to_numpy().tobytes()).hexdigest()},
    "adapters": {k: file_sha(out / "adapters" / f"{k}.pt") for k in states},
    "metrics": "primary h=5 endpoint pinball on the matched test cohort; secondary h=20 pinball, MAE and MASE_rel, median hit rate with coverage and up rate, predicted-up share, 80% interval coverage and width, raw quantile crossing",
    "contrasts": {"primary": [f"{a} - {b}" for a, b in PRIMARY], "secondary": [f"{a} - {b}" for a, b in SECONDARY], "aggregation": "mean per-example loss across seeds, then paired differences"},
    "bootstrap": {"kind": "moving block over all test sessions, event weighted ratio of sums", "block": cfg["block"], "sensitivity": cfg["block_sensitivity"], "resamples": cfg["resamples"], "seed": cfg["boot_seed"], "levels": [0.95, 1 - 0.05 / 3]}
}
lock = digest(protocol)
pf = out / "protocol.json"
if pf.exists():
    old = json.loads(pf.read_text())
    if old["lock"] != lock:
        if not args.revision:
            raise SystemExit(f"protocol changed since it was locked ({old['lock']} -> {lock}); rerun with --revision 'reason' to record why")
        rev = json.loads((out / "revisions.json").read_text()) if (out / "revisions.json").exists() else []
        rev.append({"utc": datetime.now(timezone.utc).isoformat(), "from": old["lock"], "to": lock, "reason": args.revision, "commit": commit})
        (out / "revisions.json").write_text(json.dumps(rev, indent=2) + "\n")
if not pf.exists() or json.loads(pf.read_text())["lock"] != lock:
    pf.write_text(json.dumps({"lock": lock, "written_utc": datetime.now(timezone.utc).isoformat(), "commit": commit, "dirty": dirty, **protocol}, indent=2, default=str) + "\n")
if args.lock_only:
    print(f"protocol {lock} written; stopped before the test split, nothing was computed for test rows")
    raise SystemExit(0)
with open(out / "evaluations.jsonl", "a") as fh:
    fh.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "lock": lock, "commit": commit, "label": "exploratory"}) + "\n")
print(f"protocol {lock} written before scoring the test split (exploratory)")

(out / "forecasts").mkdir(exist_ok=True)
te, tn = ix["test"], idx["test"]
t = time.time()
fill(te)
prefix_s += time.time() - t
checks["test_token_mask_all_valid"] = bool((cache["tokens"][te] == 1).all())
assert checks["test_token_mask_all_valid"]
w = {"context": ctx[tn], "target": tgt[tn], "ticker": ex["ticker"].to_numpy()[tn], "origin": ex["origin"].to_numpy()[tn]}
Q = {"persistence": Persistence().predict(w["context"], H), bname: (levels, to_numpy(native(te)))}
t = time.time()
Q[cname] = build(BACKBONES, cfg["comparator"], device=dev).predict(w["context"], H)
cname_s = time.time() - t
for k, st in states.items():
    model.fusion.load_state_dict(st)
    z, ext = inputs[k.rsplit("_s", 1)[0]]
    Q[k] = (levels, to_numpy(predict(model, cache, z, u_t, te, H, extra=ext)))
for m in cfg["swap_seeds"]:
    zs, es = conditioning("mismatch", x_t, tm_t, donor(m))
    for s in cfg["seeds"]:
        model.fusion.load_state_dict(states[f"text_s{s}"])
        Q[f"text_s{s}_swap{m}"] = (levels, to_numpy(predict(model, cache, zs, u_t, te, H, extra=es)))
    del zs, es
for k, (lv, q) in Q.items():
    assert q.shape == (len(tn), H, len(lv)) and np.isfinite(q).all(), k
    np.savez(out / "forecasts" / f"{k}.npz", levels=lv, q=q)

L = {}
for k, (lv, q) in Q.items():
    L[k] = losses(w, lv, np.sort(q, axis=-1), hz).merge(interval_stats(w, lv, q, hz), on=keys)
for v in VARIANTS:
    L[v] = L[f"{v}_s{s0}"][keys + ["true"]].assign(**{c: np.mean([L[f"{v}_s{s}"][c] for s in cfg["seeds"]], axis=0) for c in ["pinball", "abs_err"]})
L["text_swap"] = L["text"][keys + ["true"]].assign(**{c: np.mean([L[f"text_s{s}_swap{m}"][c] for s in cfg["seeds"] for m in cfg["swap_seeds"]], axis=0) for c in ["pinball", "abs_err"]})
for m in cfg["swap_seeds"]:
    L[f"text_swap{m}"] = L["text"][keys + ["true"]].assign(**{c: np.mean([L[f"text_s{s}_swap{m}"][c] for s in cfg["seeds"]], axis=0) for c in ["pinball", "abs_err"]})

# FiLM numbers are historical references from another architecture, read only and never part of the protocol
film = {"path": args.film_ref, "used": False}
fp = Path(args.film_ref)
if not fp.exists():
    film["note"] = "file not found"
else:
    F = pd.read_parquet(fp)
    film["sha"] = file_sha(fp)
    al = {m: L["text"][keys + ["true"]].merge(F.loc[F.model == m, keys + ["true", "pinball", "abs_err"]], on=keys, how="left", suffixes=("", "_film")) for m in ["text", "meta", "mismatch", bname]}
    n_ref = {m: int((F.model == m).sum()) for m in al}
    # a smoke run scores a subset of the test rows; the full run must match FiLM's rows exactly
    ok = all(len(a) == len(L["text"]) and a["pinball"].notna().all() and (args.smoke or n_ref[m] == len(a)) for m, a in al.items())
    if not ok:
        film["note"] = f"keys do not match the scored test rows ({len(L['text'])} scored rows over both horizons, FiLM rows per model {n_ref})"
    else:
        film |= {"used": True, "true_max_abs_diff": float((al[bname]["true"] - al[bname]["true_film"]).abs().max()), "native_pinball_max_abs_diff": float(np.abs(al[bname]["pinball"].to_numpy() - L[bname]["pinball"].to_numpy()).max())}
        for m in ["text", "meta", "mismatch"]:
            L[f"film_{m}"] = al[m][keys + ["true", "pinball", "abs_err"]]
if not film["used"]:
    print(f"FiLM references skipped: {film['note']} ({args.film_ref})")
pd.concat([d.assign(model=k) for k, d in L.items()], ignore_index=True).to_parquet(out / "losses.parquet", index=False)

summ = []
for k, d in L.items():
    for h, g in d.groupby("h"):
        r = {"model": k, "h": h, "n": len(g), "pinball": g["pinball"].mean(), "mae": g["abs_err"].mean(), "mase_rel": g["abs_err"].mean() / g["true"].abs().mean()}
        if "pred" in g:
            called = (g["pred"] != 0) & (g["true"] != 0)
            r |= {"hit": (np.sign(g["pred"][called]) == np.sign(g["true"][called])).mean() if called.any() else np.nan, "called": called.mean(), "up_rate": (g["true"] > 0).mean(), "pred_up": (g["pred"] > 0).mean(), "cover80": g["cover"].mean(), "width80": g["width"].mean(), "crossed": g["crossed"].mean()}
        summ.append(r)
summ = pd.DataFrame(summ)
summ.to_csv(out / "summary.csv", index=False)

cal = sessions(cfg["splits"]["test"][0], cfg["splits"]["test"][1])


def contrast(a, b, h, col, block):
    da, db = L[a][L[a].h == h], L[b][L[b].h == h]
    assert (da["ticker"].to_numpy() == db["ticker"].to_numpy()).all() and (da["origin"].to_numpy() == db["origin"].to_numpy()).all()
    r = calendar_bootstrap(da[col].to_numpy() - db[col].to_numpy(), da["origin"].to_numpy(), cal, block, n=cfg["resamples"], seed=cfg["boot_seed"])
    return {"a": a, "b": b, "h": h, "metric": col, "block": block, "rel_to_b": r["diff"] / db[col].mean(), **r}


comps = []
for a, b in PRIMARY:
    for blk in [cfg["block"]] + cfg["block_sensitivity"]:
        comps.append(contrast(a, b, 5, "pinball", blk) | {"family": "primary" if blk == cfg["block"] else "block sensitivity"})
for a, b in SECONDARY:
    comps.append(contrast(a, b, 5, "pinball", cfg["block"]) | {"family": "secondary"})
desc = [(a, b, 20, "pinball") for a, b in PRIMARY + SECONDARY] + [(a, b, h, "abs_err") for a, b in PRIMARY for h in hz]
desc += [("mismatch", bname, h, "pinball") for h in hz] + [(bname, "persistence", h, "abs_err") for h in hz] + [(cname, bname, h, "pinball") for h in hz]
desc += [("text", "text_swap", h, "pinball") for h in hz] + [("text", f"text_swap{m}", 5, "pinball") for m in cfg["swap_seeds"]]
desc += [(f"{a}_s{s}", f"{b}_s{s}" if b in VARIANTS else b, 5, "pinball") for a, b in PRIMARY + SECONDARY for s in cfg["seeds"]]
for a, b, h, col in desc:
    comps.append(contrast(a, b, h, col, cfg["block"]) | {"family": "descriptive"})
if film["used"]:
    for v in ["text", "meta", "mismatch"]:
        for h in hz:
            comps.append(contrast(v, f"film_{v}", h, "pinball", cfg["block"]) | {"family": "film reference"})
comps = pd.DataFrame(comps)
comps.to_csv(out / "comparisons.csv", index=False)
(out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")

peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.startswith("cuda") else 0


def versions():
    v = {"python": platform.python_version()}
    for p in ["numpy", "pandas", "torch", "exaone-forecast", "timestral", "sentence-transformers", "transformers", "exchange-calendars"]:
        try:
            v[p] = version(p)
        except PackageNotFoundError:
            pass
    return v


meta = {
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "commit": commit,
    "dirty": dirty,
    "args": vars(args),
    "protocol_lock": lock,
    "label": "exploratory",
    "models": {"name": model.name, "backbone": cfg["backbone"], "comparator": cfg["comparator"], "encoder": cfg["encoder"], "fusion": cfg["fusion"]},
    "checks": checks,
    "film_reference": film,
    "seconds": {"total": time.time() - t_start, "prefix_cache": prefix_s, "fits": fits.set_index("model")["seconds"].to_dict(), "validation": val_s, cname: cname_s},
    "peak_gpu_mb": peak,
    "gpu": torch.cuda.get_device_name() if dev.startswith("cuda") else None,
    "compute_cost_usd": 0,
    "cost_note": "local laptop only, no cloud or paid services",
    "versions": versions(),
    "platform": platform.platform()
}
(out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")

P = comps[comps.family == "primary"][["a", "b", "diff", "rel_to_b", "lo_0.9500", "hi_0.9500", "lo_0.9833", "hi_0.9833", "events", "sessions"]]
S = comps[comps.family == "block sensitivity"][["a", "b", "block", "diff", "lo_0.9500", "hi_0.9500", "lo_0.9833", "hi_0.9833"]]
C = comps[comps.family == "secondary"][["a", "b", "diff", "rel_to_b", "lo_0.9500", "hi_0.9500", "lo_0.9833", "hi_0.9833"]]
D = comps[comps.family == "descriptive"][["a", "b", "h", "metric", "diff", "rel_to_b", "lo_0.9500", "hi_0.9500"]]
cols = ["model", "h", "n", "pinball", "mae", "mase_rel", "hit", "called", "up_rate", "pred_up", "cover80", "width80", "crossed"]
lines = [f"# {model.name} results (test split, exploratory)", "", f"{len(tn)} test examples ({len(idx['train'])} train, {len(idx['val'])} val), {pd.Series(w['ticker']).nunique()} tickers, {pd.Series(w['origin']).nunique()} origin dates, {w['origin'].min().astype('datetime64[D]')} to {w['origin'].max().astype('datetime64[D]')}. Commit {commit[:8]}{' (dirty)' if dirty else ''}, protocol {lock}.", ""]
lines += [f"Exploratory: {protocol['label_reason']}.", ""]
lines += [f"Primary h=5 pinball contrasts on seed-averaged per-example losses, a - b (negative favors a), moving block bootstrap over test sessions, block {cfg['block']}, 95% and Bonferroni 98.33% intervals.", "", md(P), ""]
lines += ["Block length sensitivity.", "", md(S), ""]
lines += ["Secondary h=5 pinball contrasts (text_only is an ablation; meta and text_only against native are not evidence of text semantics).", "", md(C), ""]
lines += ["Fits (validation h=5 pinball at epoch 0 is the untouched EXAONE).", "", md(fits), ""]
lines += ["All models. Rows without a seed suffix are seed-averaged per-example losses; film_* rows are historical FiLM references.", "", md(summ.reindex(columns=cols)), ""]
lines += ["Descriptive contrasts (not multiplicity adjusted).", "", md(D), ""]
if film["used"]:
    R = comps[comps.family == "film reference"][["a", "b", "h", "diff", "rel_to_b", "lo_0.9500", "hi_0.9500"]]
    lines += [f"Historical FiLM references (descriptive). FiLM scales and shifts the same hidden states from one pooled text vector plus metadata, so these are different architectures; FiLM's test rows were already scored, read from {args.film_ref}. Max abs difference in true returns {film['true_max_abs_diff']:.3g}, in native EXAONE pinball {film['native_pinball_max_abs_diff']:.3g}.", "", md(R), ""]
else:
    lines += [f"Historical FiLM references skipped: {film['note']}.", ""]
(out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
