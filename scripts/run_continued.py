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
from pipeline.eventtslm import EventTSLM, build
from pipeline.train import fit, pinball, predict, take, to_numpy, weights_sha

VARIANTS = {"meta": "fusion, real metadata, text inputs set to zero", "text": "fusion, correct text and real metadata", "mismatch": "fusion, causal donor text and unchanged recipient metadata"}

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "pilot_continued.yaml"))
ap.add_argument("--out", default=str(root / "runs" / "pilot_continued"))
ap.add_argument("--device", default="cuda")
ap.add_argument("--smoke", type=int, default=0, help="first n examples per split, 2 epochs, one seed, written to <out>/smoke")
ap.add_argument("--train-only", action="store_true")
ap.add_argument("--revision", default="", help="reason for evaluating under a protocol that differs from the locked one")
args = ap.parse_args()

t_start = time.time()
# cudnn convs default to tf32, which is not float32 and makes forecasts depend on batch shape
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
cfg = yaml.safe_load(open(args.config))
bname, cname = cfg["backbone"]["name"], cfg["comparator"]["name"]
PRIMARY = [("text", "meta"), ("text", "mismatch"), ("text", bname)]
cohort = Path(args.out) / "cohort"
out = Path(args.out) / "smoke" if args.smoke else Path(args.out)
if args.smoke:
    cfg |= {"epochs": 2, "seeds": cfg["seeds"][:1], "resamples": 200}
(out / "adapters").mkdir(parents=True, exist_ok=True)
(out / "forecasts").mkdir(exist_ok=True)


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def md(df):
    fmt = lambda v: f"{v:.5f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


ex = pd.read_parquet(cohort / "examples.parquet")
arr = np.load(cohort / "arrays.npz")
split = ex["split"].to_numpy()
idx = {s: np.flatnonzero(ex["has_donor"].to_numpy() & (split == s)) for s in cfg["splits"]}
if args.smoke:
    idx = {s: i[:args.smoke] for s, i in idx.items()}
hz = cfg["horizons"]
H = max(hz)
dev = args.device

ctx, tgt = arr["context"], arr["target"]
u, ustats = standardize(arr["u"], idx["train"])
true = {h: tgt[:, h - 1] / ctx[:, -1] - 1 for h in hz}
scales = [float(np.abs(true[h][idx["train"]]).mean()) for h in hz]
prep = {"metadata": ["log1p(filings)", "log1p(minutes from latest availability to origin close)", "exhibit share", "log1p(clean content tokens)"], "metadata_mean": ustats["mean"], "metadata_std": ustats["std"], "loss_scales": dict(zip(map(str, hz), scales)), "fit_on": f"{len(idx['train'])} training examples"}
print(f"examples train {len(idx['train'])} val {len(idx['val'])} test {len(idx['test'])}, loss scales {prep['loss_scales']}")

T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
ctx_t, tgt_t, z_t, u_t = T(ctx), T(tgt), T(arr["z"]), T(u)
y0 = ctx_t[:, -1]
ix = {s: T(i, torch.long) for s, i in idx.items()}
donor = lambda s: T(np.maximum(ex[f"donor_{s}"].to_numpy(), 0), torch.long)
zin = {"meta": torch.zeros_like(z_t), "text": z_t, "mismatch": z_t[donor(cfg["donor_seed"])]}

bb = build(BACKBONES, cfg["backbone"], device=dev)
model = EventTSLM(bb, cfg["fusion"], arr["z"].shape[1], arr["u"].shape[1])
levels = bb.levels
sel = [int(np.flatnonzero(np.isclose(levels, t))[0]) for t in COMMON_LEVELS]
taus = T(COMMON_LEVELS)
sc = T(scales)
n_op = bb.n_op(H)


@torch.no_grad()
def native(rows):
    return torch.cat([bb.forward(ctx_t[rows[i:i + 256]], H) for i in range(0, len(rows), 256)])


t = time.time()
rows = T(np.concatenate(list(idx.values())), torch.long)
parts = [bb.prefix(ctx_t[rows[i:i + 256]], H) for i in range(0, len(rows), 256)]
cache = {k: torch.zeros((len(ctx),) + parts[0][k].shape[1:], device=dev) for k in parts[0]}
for i, p in zip(range(0, len(rows), 256), parts):
    for k in cache:
        cache[k][rows[i:i + 256]] = p[k]
prefix_s = time.time() - t

checks = {"token_mask_all_valid": bool((cache["tokens"][rows] == 1).all())}
base_sha = weights_sha(bb.model)
rel = lambda a, b: float(((a - b).abs() / b.abs()).max())
model.reset(0)
b = ix["val"][:256]
nat = native(b)
with torch.no_grad():
    checks["identity_same_batch_exact"] = torch.equal(model.forward(ctx_t[b], z_t[b], u_t[b], torch.ones(len(b), device=dev), H), nat)
checks["identity_cached_max_rel_diff"] = rel(predict(model, cache, z_t, u_t, b, H), nat)
before = {k: x.clone() for k, x in model.fusion.state_dict().items()}
opt = torch.optim.AdamW(model.fusion.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
grads = []
for _ in range(2):
    b = ix["train"][:cfg["batch"]]
    q = model.tail(take(cache, b), z_t[b], u_t[b], torch.ones(len(b), device=dev), H)
    loss = (pinball(q, y0[b], tgt_t[b], sel, taus, hz) / sc).mean()
    opt.zero_grad()
    loss.backward()
    grads.append({k: float(p.grad.abs().max()) for k, p in model.fusion.named_parameters()})
    assert all(np.isfinite(list(grads[-1].values())))
    opt.step()
checks["grad_abs_max_step1"] = grads[0]
checks["grad_abs_max_step2"] = grads[1]
checks["fusion_max_abs_change_after_2_steps"] = max((x - before[k]).abs().max().item() for k, x in model.fusion.state_dict().items())
checks["frozen_unchanged_after_steps"] = weights_sha(bb.model) == base_sha
checks["frozen_params"] = sum(p.numel() for p in bb.model.parameters())
checks["trainable_params"] = sum(p.numel() for p in model.fusion.parameters())
checks["frozen_requires_grad"] = sum(p.requires_grad for p in bb.model.parameters())
checks["base_training_mode_modules"] = sum(m.training for m in bb.model.modules())
print("checks", json.dumps(checks))
# the cache was built in other batch shapes, so only float32 roundoff is allowed there
assert checks["identity_same_batch_exact"] and checks["identity_cached_max_rel_diff"] < 1e-5 and checks["frozen_unchanged_after_steps"] and checks["frozen_requires_grad"] == 0 and checks["base_training_mode_modules"] == 0

cohort_sha = {"examples.parquet": file_sha(cohort / "examples.parquet"), "arrays.npz": file_sha(cohort / "arrays.npz")}
train_keys = ["lr", "weight_decay", "clip", "batch", "epochs", "patience", "donor_seed"]
fits, hists, states = [], [], {}
for v in VARIANTS:
    for s in cfg["seeds"]:
        f = out / "adapters" / f"{v}_s{s}.pt"
        key = digest(cohort_sha, {k: cfg[k] for k in train_keys}, cfg["backbone"], cfg["fusion"], prep, v, s, [len(i) for i in idx.values()])
        ck = torch.load(f, weights_only=False) if f.exists() else None
        if ck is None or ck["key"] != key:
            t = time.time()
            hist, ep = fit(model, cache, zin[v], u_t, y0, tgt_t, ix["train"], ix["val"], sel, taus, hz, sc, cfg, s)
            ck = {"name": model.name, "variant": v, "seed": s, "key": key, "fusion": {k: x.cpu() for k, x in model.fusion.state_dict().items()}, "fusion_config": cfg["fusion"], "dims": model.dims, "backbone": cfg["backbone"], "encoder": cfg["encoder"], "preprocessing": prep, "selected_epoch": ep, "history": hist, "seconds": time.time() - t, "config": cfg}
            torch.save(ck, f)
        states[f"{v}_s{s}"] = ck["fusion"]
        h = ck["history"]
        hists += [{"model": f"{v}_s{s}", "epoch": r["epoch"], "train": r["train"], "val_pinball5": r["val"][0], "val_pinball20": r["val"][1]} for r in h]
        fits.append({"model": f"{v}_s{s}", "selected_epoch": ck["selected_epoch"], "epochs_run": h[-1]["epoch"], "val_pinball5_epoch0": h[0]["val"][0], "val_pinball5": h[ck["selected_epoch"]]["val"][0], "val_pinball20": h[ck["selected_epoch"]]["val"][1], "seconds": ck["seconds"]})
        print(fits[-1])
fits = pd.DataFrame(fits)
checks["frozen_unchanged_after_training"] = weights_sha(bb.model) == base_sha
assert checks["frozen_unchanged_after_training"]

model.fusion.load_state_dict(states[f"text_s{cfg['seeds'][0]}"])
b = ix["val"][:64]
nat = native(b)
with torch.no_grad():
    full = model.forward(ctx_t[b], z_t[b], u_t[b], torch.ones(len(b), device=dev), H)
    checks["trained_event_off_same_batch_exact"] = torch.equal(model.forward(ctx_t[b], z_t[b], u_t[b], torch.zeros(len(b), device=dev), H), nat)
checks["trained_cached_vs_uncached_max_rel_diff"] = rel(predict(model, cache, z_t, u_t, b, H), full)
checks["trained_event_off_cached_max_rel_diff"] = rel(predict(model, cache, z_t, u_t, b, H, event=torch.zeros(len(ctx), device=dev)), nat)
checks["trained_event_on_vs_native_max_rel_diff"] = rel(full, nat)
print("trained checks", {k: v for k, v in checks.items() if k.startswith("trained")})
assert checks["trained_event_off_same_batch_exact"] and checks["trained_cached_vs_uncached_max_rel_diff"] < 1e-5 and checks["trained_event_off_cached_max_rel_diff"] < 1e-5
fits.to_csv(out / "fits.csv", index=False)
pd.DataFrame(hists).to_csv(out / "histories.csv", index=False)
(out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
if args.train_only:
    raise SystemExit(0)

git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
maps = ex[[c for c in ex.columns if c.startswith(("donor_", "gap_", "changed_"))]]
cohort_audit = json.loads((cohort / "audit.json").read_text())
protocol = {
    "name": model.name,
    "question": "at the first eligible close after an earnings 8-K, does correctly aligned text improve EXAONE beyond the frozen model and matched adaptation without useful text",
    "cohort": {"files": cohort_sha, "audit": cohort_audit, "examples": {s: len(i) for s, i in idx.items()}, "rules": "non-amended 8-K with Item 2.02, one example per (ticker, first session whose official close is at or after availability), 260 complete closes ending at the origin, 20 complete closes after it, no forward fill, examples without an eligible donor excluded from every variant"},
    "text": {"encoder": cfg["encoder"], "min_chars": cfg["min_chars"], "pooling": "filings averaged per example, l2", "exhibit_selection_policy": cohort_audit.get("exhibit_selection_policy", "legacy_ex99_priority")},
    "variants": {"persistence": "zero change point forecast", bname: f"frozen native {bb.name}"} | VARIANTS,
    "fusion": {"name": model.name, "config": cfg["fusion"], "module": str(model.fusion), "site": model.fusion.site, "state_shape": list(cache["h"].shape[1:]), "trainable": checks["trainable_params"], "frozen": checks["frozen_params"]},
    "preprocessing": prep,
    "hyperparameters": {k: cfg[k] for k in train_keys + ["seeds"]},
    "objective": "equal-weight mean of h=5 and h=20 pinball on sorted quantiles at 0.1..0.9 in return units, each divided by its training mean absolute return",
    "selection": "per fit, the epoch (1..max) with the lowest validation h=5 pinball, earlier epoch wins ties; early stop after 5 epochs without improvement",
    "numerics": "float32 throughout with cudnn and matmul tf32 disabled, batch 16 without accumulation, frozen prefix activations cached per example",
    "choices": ["exhibit selection follows the policy recorded in the cohort audit: item_2_02_override_v1 keeps EX-99.1, else the first exhibit 99, unless Item 2.02 names one different readable exhibit, and new cohorts record source hashes and selection reasons", "donors are drawn from the split's cohort before the no-donor exclusion, so dropping a recipient never changes another recipient's donor set", "text embeddings enter the adapter as unit-norm 384-d vectors with no further scaling; only the 4 metadata features are standardized", "the first adapter layer uses the default PyTorch Linear init, seeded by the fit seed; the output layer is zero", "epoch 0 (the untouched model) is not a selectable checkpoint", "the training loss sorts the 21 quantiles before picking 0.1..0.9, the same policy as evaluation; crossing rates are reported from the raw outputs"],
    "controls": {"donor_days": cfg["donor_days"], "donor_seed": cfg["donor_seed"], "swap_seeds": cfg["swap_seeds"], "maps_sha": hashlib.sha256(pd.util.hash_pandas_object(maps, index=False).to_numpy().tobytes()).hexdigest()},
    "adapters": {k: file_sha(out / "adapters" / f"{k}.pt") for k in states},
    "metrics": "primary h=5 endpoint pinball on the matched test cohort; secondary h=20 pinball, MAE and MASE_rel, median hit rate with coverage and up rate, predicted-up share, 80% interval coverage and width, raw quantile crossing",
    "contrasts": {"primary": [f"{a} - {b}" for a, b in PRIMARY], "aggregation": "mean per-example loss across seeds, then paired differences"},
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
        rev.append({"utc": datetime.now(timezone.utc).isoformat(), "from": old["lock"], "to": lock, "reason": args.revision, "commit": git("rev-parse", "HEAD")})
        (out / "revisions.json").write_text(json.dumps(rev, indent=2) + "\n")
if not pf.exists() or json.loads(pf.read_text())["lock"] != lock:
    pf.write_text(json.dumps({"lock": lock, "written_utc": datetime.now(timezone.utc).isoformat(), "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), **protocol}, indent=2, default=str) + "\n")
with open(out / "evaluations.jsonl", "a") as fh:
    fh.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "lock": lock, "commit": git("rev-parse", "HEAD")}) + "\n")
print(f"protocol {lock} written before scoring the test split")

te = ix["test"]
tn = idx["test"]
w = {"context": ctx[tn], "target": tgt[tn], "ticker": ex["ticker"].to_numpy()[tn], "origin": ex["origin"].to_numpy()[tn]}
Q = {"persistence": Persistence().predict(w["context"], H), bname: (levels, to_numpy(native(te)))}
t = time.time()
# timestral's scaler casts to float64, which mps does not support, and the 28M comparator is quick on cpu
Q[cname] = build(BACKBONES, cfg["comparator"], device="cpu" if dev == "mps" else dev).predict(w["context"], H)
cname_s = time.time() - t
for k, st in states.items():
    model.fusion.load_state_dict(st)
    Q[k] = (levels, to_numpy(predict(model, cache, zin[k.rsplit("_s", 1)[0]], u_t, te, H)))
    if k.startswith("text"):
        for s in cfg["swap_seeds"]:
            Q[f"{k}_swap{s}"] = (levels, to_numpy(predict(model, cache, z_t[donor(s)], u_t, te, H)))
for k, (lv, q) in Q.items():
    assert q.shape == (len(tn), H, len(lv)) and np.isfinite(q).all(), k
    np.savez(out / "forecasts" / f"{k}.npz", levels=lv, q=q)

keys = ["ticker", "origin", "h"]
L = {}
for k, (lv, q) in Q.items():
    L[k] = losses(w, lv, np.sort(q, axis=-1), hz).merge(interval_stats(w, lv, q, hz), on=keys)
for v in VARIANTS:
    L[v] = L[f"{v}_s{cfg['seeds'][0]}"][keys + ["true"]].assign(**{c: np.mean([L[f"{v}_s{s}"][c] for s in cfg["seeds"]], axis=0) for c in ["pinball", "abs_err"]})
L["text_swap"] = L["text"][keys + ["true"]].assign(**{c: np.mean([L[f"text_s{s}_swap{m}"][c] for s in cfg["seeds"] for m in cfg["swap_seeds"]], axis=0) for c in ["pinball", "abs_err"]})
for m in cfg["swap_seeds"]:
    L[f"text_swap{m}"] = L["text"][keys + ["true"]].assign(**{c: np.mean([L[f"text_s{s}_swap{m}"][c] for s in cfg["seeds"]], axis=0) for c in ["pinball", "abs_err"]})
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
desc = [(a, b, 20, "pinball") for a, b in PRIMARY] + [(a, b, h, "abs_err") for a, b in PRIMARY for h in hz]
desc += [(v, bname, h, "pinball") for v in ["meta", "mismatch"] for h in hz] + [(bname, "persistence", h, "abs_err") for h in hz] + [(cname, bname, h, "pinball") for h in hz]
desc += [("text", "text_swap", h, "pinball") for h in hz] + [("text", f"text_swap{m}", 5, "pinball") for m in cfg["swap_seeds"]]
desc += [(f"{a}_s{s}", f"{b}_s{s}" if b in VARIANTS else b, 5, "pinball") for a, b in PRIMARY for s in cfg["seeds"]]
for a, b, h, col in desc:
    comps.append(contrast(a, b, h, col, cfg["block"]) | {"family": "descriptive"})
comps = pd.DataFrame(comps)
comps.to_csv(out / "comparisons.csv", index=False)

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
    "commit": git("rev-parse", "HEAD"),
    "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    "args": vars(args),
    "protocol_lock": lock,
    "models": {"name": model.name, "backbone": cfg["backbone"], "comparator": cfg["comparator"], "encoder": cfg["encoder"], "fusion": cfg["fusion"]},
    "checks": checks,
    "seconds": {"total": time.time() - t_start, "prefix_cache": prefix_s, "fits": fits.set_index("model")["seconds"].to_dict(), cname: cname_s},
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
D = comps[comps.family == "descriptive"][["a", "b", "h", "metric", "diff", "rel_to_b", "lo_0.9500", "hi_0.9500"]]
cols = ["model", "h", "n", "pinball", "mae", "mase_rel", "hit", "called", "up_rate", "pred_up", "cover80", "width80", "crossed"]
lines = [f"# {model.name} results (test split)", "", f"{len(tn)} test examples ({len(idx['train'])} train, {len(idx['val'])} val), {pd.Series(w['ticker']).nunique()} tickers, {pd.Series(w['origin']).nunique()} origin dates, {w['origin'].min().astype('datetime64[D]')} to {w['origin'].max().astype('datetime64[D]')}. Commit {meta['commit'][:8]}{' (dirty)' if meta['dirty'] else ''}, protocol {lock}.", ""]
lines += ["Primary h=5 pinball contrasts on seed-averaged per-example losses, a - b (negative favors a), moving block bootstrap over test sessions, block 40, 95% and Bonferroni 98.33% intervals.", "", md(P), ""]
lines += ["Block length sensitivity.", "", md(S), ""]
lines += ["Fits (validation h=5 pinball at epoch 0 is the untouched EXAONE).", "", md(fits), ""]
lines += ["All models. Rows without a seed suffix are seed-averaged per-example losses.", "", md(summ.reindex(columns=cols)), ""]
lines += ["Descriptive contrasts (not multiplicity adjusted).", "", md(D), ""]
(out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
