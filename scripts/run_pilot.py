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
import yaml

root = Path(__file__).resolve().parents[1]
# run by path, so the repo root is not on sys.path
sys.path.insert(0, str(root))
from backbones import BACKBONES
from backbones.naive import Persistence
from encoders import ENCODERS
from encoders.transforms import fit_projection, project
from fusion import FUSIONS
from pipeline.data import load_closes, make_windows, origins, split_origins
from pipeline.evaluate import losses, paired_bootstrap, summarize
from pipeline.events import delay_events, load_events, mismatch_tickers, shuffle_within_session
from pipeline.eventtslm import build

VARIANTS = ["events", "count", "zeros", "shuffled", "mismatched", "delayed"]

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(root / "configs" / "pilot.yaml"))
ap.add_argument("--out", default=str(root / "runs" / "pilot"))
ap.add_argument("--models", nargs="+", default=["persistence", "exaone", "exaone_vendor", "timestral", "timestral_5m"] + [f"timestral+{v}" for v in VARIANTS])
ap.add_argument("--split", default="test")
ap.add_argument("--device", default="cpu")
ap.add_argument("--limit", type=int, default=0, help="keep only the first n origins, for smoke runs")
args = ap.parse_args()


def digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def load_model(name, cfg, device):
    return Persistence() if name == "persistence" else build(BACKBONES, cfg[name], device=device)


def forecast(model, ctx, horizon, batch, cov=None):
    parts = []
    for i in range(0, len(ctx), batch):
        kw = {} if cov is None else {"past_covariates": cov[i:i + batch]}
        levels, q = model.predict(ctx[i:i + batch], horizon, **kw)
        parts.append(q)
    return np.asarray(levels, dtype=np.float64), np.concatenate(parts).astype(np.float32)


def text_features(ev, cfg, device, cache):
    f = cache / f"emb_{digest(ev['event_id'].tolist(), ev['text'].tolist(), cfg['encoder'])}.npy"
    if f.exists():
        x = np.load(f)
    else:
        x = build(ENCODERS, cfg["encoder"], device=device).encode(ev["text"])[0]
        np.save(f, x)
    # projection is fit on pre-validation filings only, never on the test period
    fit = (ev["available_at"] < pd.Timestamp(cfg["val_start"], tz="UTC")).to_numpy()
    assert fit.sum() > cfg["text_dims"], "not enough training-period events to fit the projection"
    return project(x, fit_projection(x[fit], cfg["text_dims"])), int(fit.sum())


def event_covariates(variant, ev, x, closes, w, cfg):
    rng = np.random.default_rng(cfg["seed"])
    tickers = list(closes.columns)
    match variant:
        case "shuffled":
            ev = shuffle_within_session(ev, rng)
        case "mismatched":
            ev = mismatch_tickers(ev, tickers, rng)
        case "delayed":
            ev = delay_events(ev, cfg["delay_sessions"])
        case "count":
            x = np.zeros_like(x)
        case "zeros":
            ev, x = ev.iloc[:0], x[:0]
    return build(FUSIONS, cfg["fusion"], context_len=cfg["context_len"])(ev, x, closes.index, tickers, w)


def md(df):
    cols = list(df.columns)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def versions():
    out = {"python": platform.python_version()}
    for p in ["numpy", "pandas", "scipy", "torch", "exaone-forecast", "timestral", "sentence-transformers", "exchange-calendars"]:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


cfg = yaml.safe_load(open(args.config))
np.random.seed(cfg["seed"])
out = Path(args.out)
(out / "forecasts").mkdir(parents=True, exist_ok=True)
(out / "markers").mkdir(exist_ok=True)

closes = load_closes(root / cfg["prices"])
H = max(cfg["horizons"])
o = origins(closes, closes.index[0], closes.index[-1], cfg["stride"])
o = split_origins(closes, o, H, cfg["val_start"], cfg["test_start"])[args.split]
if args.limit:
    o = o[:args.limit]
w = make_windows(closes, o, cfg["context_len"], H)
idx = pd.DataFrame({"ticker": w["ticker"], "origin": w["origin"]})
wkey = digest(pd.util.hash_pandas_object(idx, index=False).to_numpy().tobytes(), cfg["context_len"], H)
idx.to_parquet(out / "windows.parquet", index=False)
o = pd.DatetimeIndex(idx.origin.unique())
print(f"{args.split}: {len(o)} origins x {idx.ticker.nunique()} tickers = {len(idx)} windows, {o[0].date()} to {o[-1].date()}")

ev, info = None, {}
if any("+" in m for m in args.models):
    ev = load_events(root / cfg["events"], tickers=list(closes.columns))
    info["events_sha256"] = hashlib.sha256((root / cfg["events"]).read_bytes()).hexdigest()
    cnt = event_covariates("count", ev, np.zeros((len(ev), 0)), closes, w, cfg)[:, -1]
    idx["events_in_context"] = cnt.sum(axis=1).astype(int)
    idx["recent_event"] = cnt[:, -5:].sum(axis=1) > 0
    idx.to_parquet(out / "windows.parquet", index=False)
    info |= {"events": len(ev), "recent_event_windows": int(idx.recent_event.sum())}
    print(f"events: {len(ev)} usable, {info['recent_event_windows']} windows with an event in the last 5 sessions")

models, x = {}, None
for name in args.models:
    base, _, variant = name.partition("+")
    assert not variant or variant in VARIANTS, f"unknown variant {variant}"
    f = out / "forecasts" / f"{name}.npz"
    ecfg = {k: cfg[k] for k in ["encoder", "text_dims", "fusion", "delay_sessions", "seed", "val_start"]} | {"events": info["events_sha256"]} if variant else None
    mkey = digest(wkey, name, cfg.get(base), ecfg)
    if f.exists() and str(np.load(f)["key"]) == mkey:
        print(f"{name}: cached")
        continue
    t = time.time()
    if base not in models:
        models[base] = load_model(base, cfg, args.device)
    cov = None
    if variant:
        if x is None:
            (out / "cache").mkdir(exist_ok=True)
            x, info["projection_fit_events"] = text_features(ev, cfg, args.device, out / "cache")
            print(f"text features {x.shape}, projection fit on {info['projection_fit_events']} events before {cfg['val_start']}")
        cov = event_covariates(variant, ev, x, closes, w, cfg)
    levels, q = forecast(models[base], w["context"], H, cfg["batch"], cov)
    sec = time.time() - t
    assert q.shape == (len(idx), H, len(levels)), (name, q.shape)
    assert np.isfinite(q).all(), f"{name} produced non-finite forecasts"
    np.savez(f, levels=levels, q=q, key=mkey, windows=wkey, seconds=sec)
    (out / "markers" / f"{name}.ok").write_text(f"{datetime.now(timezone.utc).isoformat()} {len(idx)} windows {sec:.1f}s\n")
    print(f"{name}: {len(idx)} windows in {sec:.1f}s")

L = {}
for f in sorted((out / "forecasts").glob("*.npz")):
    z = np.load(f)
    if str(z["windows"]) == wkey:
        L[f.stem] = losses(w, z["levels"], z["q"], cfg["horizons"])
table = pd.concat([summarize(d).assign(model=m) for m, d in L.items()], ignore_index=True)
table = table[["model"] + [c for c in table.columns if c != "model"]]

pairs = [(m, "persistence") for m in L if m != "persistence" and "+" not in m]
pairs += [("timestral", "exaone"), ("exaone", "exaone_vendor"), ("timestral", "timestral_5m"), ("timestral+zeros", "timestral")]
pairs += [(f"timestral+{v}", "timestral+zeros") for v in VARIANTS if v != "zeros"]
pairs += [("timestral+events", f"timestral+{v}") for v in ["count", "shuffled", "mismatched", "delayed"]]
ev_keys = idx.loc[idx["recent_event"], ["ticker", "origin"]] if "recent_event" in idx else None
comps = []
for a, b in pairs:
    if a not in L or b not in L:
        continue
    for s in ["all", "recent_event"] if "+" in a and "+" in b and ev_keys is not None else ["all"]:
        for h in cfg["horizons"]:
            for col in ["abs_err", "pinball"]:
                # persistence is a point forecast, it has no pinball loss
                if col == "pinball" and "persistence" in (a, b):
                    continue
                da, db = L[a][L[a].h == h], L[b][L[b].h == h]
                if s == "recent_event":
                    da, db = da.merge(ev_keys, on=["ticker", "origin"]), db.merge(ev_keys, on=["ticker", "origin"])
                r = paired_bootstrap(da, db, col, block=-(-h // cfg["stride"]), seed=cfg["seed"])
                comps.append({"a": a, "b": b, "subset": s, "h": h, "metric": col, **r})
comps = pd.DataFrame(comps)

strat = pd.DataFrame()
if ev_keys is not None:
    flag = idx[["ticker", "origin", "recent_event"]]
    parts = []
    for m, d in L.items():
        if m.startswith("timestral"):
            g = d.merge(flag, on=["ticker", "origin"]).groupby(["h", "recent_event"])
            parts.append(g.agg(n=("abs_err", "size"), mae_ret=("abs_err", "mean"), zero=("zero_err", "mean")).reset_index().assign(model=m))
    strat = pd.concat(parts, ignore_index=True)
    strat = strat.assign(mase_rel=strat.mae_ret / strat.zero)[["model", "h", "recent_event", "n", "mae_ret", "mase_rel"]]

pd.concat([d.assign(model=m) for m, d in L.items()], ignore_index=True).to_parquet(out / "losses.parquet", index=False)
table.to_csv(out / "summary.csv", index=False)
comps.to_csv(out / "comparisons.csv", index=False)
strat.to_csv(out / "stratified.csv", index=False)

git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
prices_manifest = root / Path(cfg["prices"]).parent / "manifest.json"
meta = {
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "commit": git("rev-parse", "HEAD"),
    "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    "args": vars(args),
    "config": cfg,
    "windows": {"split": args.split, "n": len(idx), "origins": len(o), "first_origin": str(o[0].date()), "last_origin": str(o[-1].date()), "tickers": int(idx.ticker.nunique()), "key": wkey},
    "prices_manifest_sha256": json.loads(prices_manifest.read_text())["sha256"] if prices_manifest.exists() else None,
    "events": info,
    "seconds": {m: float(np.load(out / "forecasts" / f"{m}.npz")["seconds"]) for m in L},
    "versions": versions(),
    "platform": platform.platform()
}
(out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")

lines = [f"# Pilot results ({args.split} split)", "", f"{len(idx)} windows: {len(o)} origins from {o[0].date()} to {o[-1].date()}, {idx.ticker.nunique()} tickers, context {cfg['context_len']}, stride {cfg['stride']}. Commit {meta['commit'][:8]}{' (dirty)' if meta['dirty'] else ''}.", "", md(table)]
if len(comps):
    lines += ["", "Paired differences a - b (negative means a is better), moving block bootstrap over origins, 95% interval.", "", md(comps)]
if len(strat):
    lines += ["", f"Timestral variants split by whether the ticker had an event in the 5 sessions up to the origin ({info['recent_event_windows']} of {len(idx)} windows).", "", md(strat)]
(out / "summary.md").write_text("\n".join(lines) + "\n")
(out / "markers" / "eval.ok").write_text(f"{meta['finished_utc']} {', '.join(L)}\n")
print("\n".join(lines))
