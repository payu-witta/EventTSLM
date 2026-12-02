import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

from hypper.metrics import batch_mean

PAPER = {35: (0.00074, 0.00048860), 70: (0.00340, 0.00064780), 140: (0.00120, 0.0010756)}
NAME = re.compile(r"t(\d+)_(notext|full)_(zip|sorted)_s(\d)_(stage1|hf)(_r\d|_e30|_shuf)?$")
ARMS = ("full", "notext")
TAGS = {"_e30": "30 epochs", "_shuf": "shuffled split, 10 epochs"}
GDP = "3"
EPOCH = re.compile(r"^Vali Combined Loss: \S+, Vali MSE Loss: (\S+), Vali MAE Loss: ([^\s,]+)(?:, Vali Contrastive Loss: \S+)?\s+Test Combined loss: \S+, Test MSE Loss: (\S+), Test MAE Loss: ([^\s,]+)", re.M)
BEST = re.compile(r"Saving Best Model @ iter(\d+)")
EVAL = re.compile(r"Evaluation results: Combined=\S+, MSE=(\S+), MAE=([^\s,]+)")
DONE = re.compile(r'DONE (\{.*\})')
RUN = re.compile(r"RUN mode=(\S+) len=(\S+) order=(\S+) seed=(\S*) init=(\S*) code=(\S+) host=(\S+) start=(\S+)")


def load(runs, name):
    z = np.load(runs / name / "eval_test" / "pred.npz")
    tgt = z["target_scaled"].astype(np.float64)
    return z, ((z["pred_scaled"] - tgt) ** 2).mean(axis=(1, 2)), ((z["seq_scaled"][:, :, -1:] - tgt) ** 2).mean(axis=(1, 2))


def day(i):
    return i.split("/")[3][:8]


def z_by_date(d, ids):
    days = np.array([day(i) for i in ids])
    u = d - d.mean()
    c = np.array([u[days == g].sum() for g in np.unique(days)])
    return d.sum() / (len(c) / (len(c) - 1) * (c ** 2).sum()) ** 0.5


def collect(root):
    rows = []
    for run in sorted(glob.glob(os.path.join(root, "runs", "*"))):
        if not os.path.isdir(run):
            continue
        name = os.path.basename(run)
        logs = sorted(glob.glob(os.path.join(root, "logs", f"slurm-{name}-*.out")))
        text = Path(logs[-1]).read_text(errors="replace") if logs else ""
        row = {"name": name, "log": os.path.basename(logs[-1]) if logs else None}
        m = RUN.search(text)
        if m:
            row.update(dict(zip(("mode", "len", "order", "seed", "init", "code", "host", "start"), m.groups())))
        epochs = [[float(x) for x in g] for g in EPOCH.findall(text)]
        if epochs:
            row["epochs"] = [{"vali_mse": e[0], "vali_mae": e[1], "test_mse": e[2], "test_mae": e[3]} for e in epochs]
            row["best_epoch"] = [int(x) for x in BEST.findall(text)][-1] if BEST.search(text) else None
        m = EVAL.search(text)
        if m:
            row["readme_mse"], row["readme_mae"] = float(m.group(1)), float(m.group(2))
        row["done"] = [json.loads(x) for x in DONE.findall(text)]
        row["ended"] = "END " in text
        for f in ("meta.json", "recomputed.json"):
            p = os.path.join(run, "eval_test", f)
            if os.path.exists(p):
                row[f[:-5]] = json.loads(Path(p).read_text())
        rows.append(row)

    (root / "runs" / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        model = r.get("recomputed", {}).get("model", {})
        print(r["name"], "epochs_done", len(r.get("epochs", [])), "best_epoch", r.get("best_epoch"), "readme_mse", r.get("readme_mse"), "export_mse", r.get("meta", {}).get("upstream_mse"), "example_mean_mse", model.get("mse_example_mean"), "ended", r["ended"])


def splits(runs):
    from hypper.runtime import add_args, load_data, seed_all, set_order

    p = argparse.ArgumentParser()
    add_args(p)
    set_order("zip")
    res = {}
    for L in (35, 70, 140):
        for seed in (0, 1, 2):
            seed_all(seed)
            data = load_data(p.parse_args(["--seq-len", str(L), "--pred-len", str(L), "--shuffle"]))
            res[f"{L}_{seed}"] = {k: [r[0] for r in getattr(data, f"{k}_set").rows] for k in ("train", "test", "vali")}
    (runs / "shuffled_splits.json").write_text(json.dumps(res))


def pairs(runs):
    rows = {r["name"]: r for r in json.loads((runs / "summary.json").read_text())}

    def rec(name, key="model"):
        return rows.get(name, {}).get("recomputed", {}).get(key, {}).get("mse_batch_mean")

    def vali(name):
        return min(e["vali_mse"] for e in rows[name]["epochs"])

    def log_gap(name):
        r = rows[name]
        return abs(r["epochs"][r["best_epoch"] - 1]["test_mse"] - r["meta"]["upstream_mse"])

    def fmt(x):
        return "pending" if x is None else f"{x:.8f}"

    def paired(full, removed):
        a, ea, _ = load(runs, full)
        b, eb, _ = load(runs, removed)
        assert (a["ids"] == b["ids"]).all() and np.array_equal(a["target_scaled"], b["target_scaled"])
        d = ea - eb
        return f"{d.mean() / (d.std(ddof=1) / len(d) ** 0.5):+.2f} / {z_by_date(d, a['ids']):+.2f} | {100 * (d < 0).mean():.1f}%"

    groups = {}
    for name in rows:
        m = NAME.match(name)
        if m and rec(name) is not None:
            L, arm, order, seed, init, tail = m.groups()
            groups.setdefault((int(L), order, init, TAGS.get(tail, "10 epochs"), arm), {})[int(seed)] = name

    for L in (35, 70, 140):
        paper_no, paper_full = PAPER[L]
        for order in ("zip", "sorted"):
            for init in ("stage1", "hf"):
                for tag in ("10 epochs", "30 epochs", "shuffled split, 10 epochs"):
                    arms = {a: groups.get((L, order, init, tag, a), {}) for a in ARMS}
                    if not any(arms.values()):
                        continue
                    print(f"\n### {L} bars, {order} order, MOMENT init {init}, {tag}")
                    print(f"paper: text removed {paper_no}, full {paper_full}")
                    print("| seed | full retrained | text removed | full vs text removed | paired z by example / by date | examples where full is better | best epoch full / removed | best validation MSE full / removed | repeat-last-bar, same examples | released checkpoint, same examples | released vs text removed | paired z by example / by date | examples where released is better | released vs full retrained | paired z by example / by date | examples where released is better |")
                    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
                    for s in sorted(set().union(*[set(v) for v in arms.values()])):
                        f, n = (rec(arms[a][s]) if s in arms[a] else None for a in ARMS)
                        change = f"{100 * (f / n - 1):+.1f}% | {paired(arms['full'][s], arms['notext'][s])}" if f and n else " | | "
                        be = " / ".join(str(rows[arms[a][s]].get("best_epoch")) if s in arms[a] else "-" for a in ARMS)
                        bv = " / ".join(f"{vali(arms[a][s]):.6f}" if s in arms[a] else "-" for a in ARMS)
                        own = next(arms[a][s] for a in ARMS if s in arms[a])
                        rel = f"e{L}_full_{order}_shuf_s{s}" if "shuffled" in tag else f"e{L}_full_{order}"
                        ckpt = rec(rel)
                        paper_style = f"{100 * (ckpt / n - 1):+.1f}% | {paired(rel, arms['notext'][s])}" if ckpt and n else " | | "
                        rel_full = f"{100 * (ckpt / f - 1):+.1f}% | {paired(rel, arms['full'][s])}" if ckpt and f else " | | "
                        print(f"| {s} | {fmt(f)} | {fmt(n)} | {change} | {be} | {bv} | {fmt(rec(own, 'persistence_last_bar'))} | {fmt(ckpt)} | {paper_style} | {rel_full} |")
                    means = {a: float(np.mean([rec(v) for v in arms[a].values()])) if arms[a] else None for a in ARMS}
                    both = sorted(set(arms["full"]) & set(arms["notext"]))
                    change = f"{100 * (np.mean([rec(arms['full'][s]) for s in both]) / np.mean([rec(arms['notext'][s]) for s in both]) - 1):+.1f}% over seeds {both}" if both else ""
                    mv = " / ".join(f"{np.mean([vali(v) for v in arms[a].values()]):.6f}" if arms[a] else "-" for a in ARMS)
                    print(f"| mean | {fmt(means['full'])} | {fmt(means['notext'])} | {change} | | | | {mv} | | | | | | | | |")
                    gap = max(log_gap(v) for a in ARMS for v in arms[a].values())
                    print(f"largest difference between an export and its training log at the best epoch: {gap:.2e}")


def overlap(runs):
    saved = json.loads((runs / "shuffled_splits.json").read_text())
    parts = ("all test examples", "date also in train", "date not in train")
    print("| horizon | seed | part | n | full, mean over examples | text removed | full vs text removed | paired z by date | examples where full is better | repeat-last-bar |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for L in (35, 70, 140):
        acc = {p: [] for p in parts}
        for s in (0, 1, 2):
            names = [f"t{L}_{arm}_zip_s{s}_stage1_shuf" for arm in ARMS]
            if not all((runs / n / "eval_test" / "pred.npz").exists() for n in names):
                continue
            (a, ef, last), (b, en, _) = load(runs, names[0]), load(runs, names[1])
            ids = a["ids"]
            sp = saved[f"{L}_{s}"]
            assert list(ids) == sp["test"] and (ids == b["ids"]).all()
            seen = np.isin([day(i) for i in ids], [day(i) for i in sp["train"]])
            for part, m in zip(parts, (np.ones(len(ids), bool), seen, ~seen)):
                d = ef[m] - en[m]
                acc[part].append((ef[m].mean(), en[m].mean(), last[m].mean()))
                print(f"| {L} | {s} | {part} | {m.sum()} | {ef[m].mean():.8f} | {en[m].mean():.8f} | {100 * (ef[m].mean() / en[m].mean() - 1):+.1f}% | {z_by_date(d, ids[m]):+.2f} | {100 * (d < 0).mean():.1f}% | {last[m].mean():.8f} |")
        for part, v in acc.items():
            if v:
                f, n, p = np.mean(v, axis=0)
                print(f"| {L} | mean of {len(v)} seeds | {part} | | {f:.8f} | {n:.8f} | {100 * (f / n - 1):+.1f}% | | | {p:.8f} |")


def perm(runs):
    sets = (
        ("released", "e{L}_full_zip", "p{L}_{scheme}_zip_s{s}", None),
        ("retrained, shuffled split", "t{L}_full_zip_s{s}_stage1_shuf", "x{L}_{scheme}_zip_shuf_s{s}", "t{L}_notext_zip_s{s}_stage1_shuf"),
        ("retrained, README split, 30 epochs", "t{L}_full_zip_s{s}_stage1_e30", "y{L}_{scheme}_zip_s{s}_e30", "t{L}_notext_zip_s{s}_stage1_e30")
    )
    print("| model | horizon | scheme | seed | MSE factual text | MSE permuted text | change | paired z by example / by date | examples worse | forecast shift / factual MSE | text-removed arm, same examples |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for model, base_name, perm_name, other_name in sets:
        for L in (35, 70, 140):
            for scheme in ("all", "type"):
                for s in (0, 1, 2):
                    name = perm_name.format(L=L, scheme=scheme, s=s)
                    if not (runs / name / "eval_test" / "pred.npz").exists():
                        continue
                    base, e0, _ = load(runs, base_name.format(L=L, s=s))
                    z, e1, _ = load(runs, name)
                    assert (z["ids"] == base["ids"]).all() and np.array_equal(z["target_scaled"], base["target_scaled"]) and (z["text_ids"] != z["ids"]).all()
                    shift = ((z["pred_scaled"].astype(np.float64) - base["pred_scaled"]) ** 2).mean(axis=(1, 2))
                    d = e1 - e0
                    other = ""
                    if other_name:
                        o, e2, _ = load(runs, other_name.format(L=L, s=s))
                        assert (o["ids"] == base["ids"]).all()
                        other = f"{batch_mean(e2):.8f}"
                    print(f"| {model} | {L} | {scheme} | {s} | {batch_mean(e0):.8f} | {batch_mean(e1):.8f} | {100 * (batch_mean(e1) / batch_mean(e0) - 1):+.2f}% | {d.mean() / (d.std(ddof=1) / len(d) ** 0.5):+.2f} / {z_by_date(d, z['ids']):+.2f} | {100 * (e1 > e0).mean():.1f}% | {batch_mean(shift) / batch_mean(e0):.3f} | {other} |")


def members(runs):
    print("| horizon | split | event type | n | model MSE | repeat-last-bar MSE | ratio of means | median per-example ratio |")
    print("|---|---|---|---|---|---|---|---|")
    pool = {}
    for L in (35, 70, 140):
        for split, name in (("train", f"m{L}_train_zip"), ("test", f"e{L}_full_zip"), ("vali", f"m{L}_vali_zip")):
            z, e, p = load(runs, name)
            pool.setdefault(L, []).append((e, p))
            for t in ["all"] + sorted(set(z["event_type"].tolist())):
                m = np.ones(len(e), bool) if t == "all" else z["event_type"] == t
                print(f"| {L} | {split} | {t} | {m.sum()} | {e[m].mean():.8f} | {p[m].mean():.8f} | {e[m].mean() / p[m].mean():.3f} | {np.median(e[m] / p[m]):.3f} |")

    print("\n| horizon | examples | released model, all examples | mean over random 20 percent draws | sd | 2.5th to 97.5th percentile | paper value | share of draws at or above paper | share of draws where model beats repeat-last-bar |")
    print("|---|---|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(0)
    for L, parts in pool.items():
        e = np.concatenate([a for a, _ in parts])
        p = np.concatenate([b for _, b in parts])
        n = len(e)
        draws = np.array([rng.permutation(n)[int(0.6 * n):int(0.8 * n)] for _ in range(20000)])
        m, q = e[draws].mean(axis=1), p[draws].mean(axis=1)
        a, b = np.percentile(m, [2.5, 97.5])
        paper = PAPER[L][1]
        print(f"| {L} | {n} | {e.mean():.8f} | {m.mean():.8f} | {m.std():.8f} | {a:.8f} to {b:.8f} | {paper} | {(m >= paper).mean():.3f} | {(m < q).mean():.4f} |")


def own_split(runs):
    def typed(name):
        z, e, p = load(runs, name)
        return z["ids"], z["event_type"].astype(str), e, p

    def stats(e, p):
        return f"{len(e)} | {e.mean():.8f} | {p.mean():.8f} | {e.mean() / p.mean():.3f} | {np.median(e / p):.3f}"

    print("### README-protocol checkpoints on their own train and test splits, 35 bars")
    print("| epochs | arm | seed | split | events | n | model MSE | repeat-last-bar MSE | ratio of means | median per-example ratio |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for epochs, tail in ((10, ""), (30, "_e30")):
        for arm in ARMS:
            for s in (0, 1, 2):
                test = f"t35_{arm}_zip_s{s}_stage1{tail}"
                test = test if (runs / test / "eval_test" / "pred.npz").exists() else test + "_r2"
                if not (runs / f"r35_{arm}_train_zip_s{s}{tail}" / "eval_test" / "pred.npz").exists():
                    continue
                for split, name in (("train", f"r35_{arm}_train_zip_s{s}{tail}"), ("test", test)):
                    _, types, e, p = typed(name)
                    for ev, m in (("all", np.ones(len(e), bool)), ("GDP", types == GDP)):
                        print(f"| {epochs} | {arm} | {s} | {split} | {ev} | {stats(e[m], p[m])} |")

    print("\n### Shuffled-split full checkpoints on their own splits")
    print("| horizon | seed | own split | n | model MSE | repeat-last-bar MSE | ratio of means | median per-example ratio |")
    print("|---|---|---|---|---|---|---|---|")
    own = {}
    for L in (35, 70, 140):
        for s in (0, 1, 2):
            parts = [typed(n) for n in (f"s{L}_full_train_zip_shuf_s{s}", f"t{L}_full_zip_s{s}_stage1_shuf", f"s{L}_full_vali_zip_shuf_s{s}")]
            for split, (_, _, e, p) in zip(("train", "test", "validation"), parts):
                print(f"| {L} | {s} | {split} | {stats(e, p)} |")
            own[L, s] = [np.concatenate([x[k] for x in parts]) for k in range(4)]

    print("\n### The same examples regrouped by the README split, beside the released checkpoint")
    print("| horizon | model | events | README train n | README test n | median ratio, README train | median ratio, README test | test over train | ratio of means, README train | ratio of means, README test |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for L in (35, 70, 140):
        rel = [typed(n) for n in (f"m{L}_train_zip", f"e{L}_full_zip", f"m{L}_vali_zip")]
        tr, te = set(rel[0][0].tolist()), set(rel[1][0].tolist())
        models = [("released", [np.concatenate([x[k] for x in rel]) for k in range(4)])] + [(f"shuffled, seed {s}", own[L, s]) for s in (0, 1, 2)]
        for label, (ids, types, e, p) in models:
            assert len(set(ids.tolist())) == len(ids) == len(rel[0][0]) + len(rel[1][0]) + len(rel[2][0])
            a, b = np.array([i in tr for i in ids]), np.array([i in te for i in ids])
            for ev, m in (("all", np.ones(len(e), bool)), ("GDP", types == GDP)):
                ma, mb = np.median((e / p)[a & m]), np.median((e / p)[b & m])
                print(f"| {L} | {label} | {ev} | {(a & m).sum()} | {(b & m).sum()} | {ma:.3f} | {mb:.3f} | {mb / ma:.3f} | {e[a & m].mean() / p[a & m].mean():.3f} | {e[b & m].mean() / p[b & m].mean():.3f} |")


COMMANDS = {"collect": collect, "splits": splits, "pairs": pairs, "overlap": overlap, "perm": perm, "members": members, "own-split": own_split}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tables built from saved evaluation runs.")
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("path", type=Path, help="Runs directory. For collect, the directory that holds runs/ and logs/.")
    args = p.parse_args()
    COMMANDS[args.command](args.path)
