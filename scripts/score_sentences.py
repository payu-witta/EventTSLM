"""Ask GLiDE, one sentence at a time, whether a press-release sentence is news or filler, and cache the answer.

Used for the week 2 B6 pilot, which GLiDE-0.8B failed (72.5% agreement with 200 hand labels, under the 85% bar), so no highlighter was built.
Runs in its own environment (requirements-glide.txt), since GLiDE needs a newer transformers than EXAONE.
Sentences with a digit are never scored: any highlighter would keep them, as the boilerplate filter does.
Scores are keyed by the normalized sentence, so a sentence that repeats across releases is scored once and reruns only score new ones.

  --cohort runs/b5_small/cohort   score every sentence of the cohort's releases
  --sentences file.parquet        score the 'sentence' column of a file (the pilot)
"""
import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from pipeline.boilerplate import key, sentences

QUESTION = {"news": {"type": "noul", "instructions": (
    "This is one sentence from a company's quarterly earnings press release. Does it report company-specific news: results for the period, "
    "what drove them, business events, or the outlook? Answer false for legal or forward-looking-statement disclaimers, definitions of "
    "measures, company descriptions, call or webcast logistics, contact details, table headers, names, and greetings.")}}

ap = argparse.ArgumentParser()
ap.add_argument("--cohort", nargs="*", default=[])
ap.add_argument("--sentences", default=None)
ap.add_argument("--out", required=True, help="parquet cache with columns key, p_news")
ap.add_argument("--model", default=str(Path.home() / "models" / "GLiDE-0.8B"))
ap.add_argument("--device", default="mps")
ap.add_argument("--chunk", type=int, default=512, help="sentences per save, so a long run can resume")
args = ap.parse_args()

todo = []
for c in args.cohort:
    fl = pd.read_parquet(Path(c) / "filings.parquet")
    tx = dict(pd.read_parquet(Path(c) / "texts.parquet").values)
    todo += [s for h in fl.loc[fl.source != "missing", "sha"].unique() for s in sentences(tx[h])]
if args.sentences:
    todo += pd.read_parquet(args.sentences)["sentence"].tolist()
first = {}
for s in todo:
    if not re.search(r"\d", s):
        first.setdefault(key(s), s)

out = Path(args.out)
done = pd.read_parquet(out) if out.exists() else pd.DataFrame({"key": [], "p_news": []})
left = [k for k in first if k not in set(done["key"])]
print(f"{len(first)} unique sentences without digits, {len(done)} cached, {len(left)} to score", flush=True)
if not left:
    raise SystemExit(0)

sys.path.insert(0, args.model)
from glide import Glide

model = Glide.from_pretrained(args.model, device=args.device, vision=False)
t = time.time()
for i in range(0, len(left), args.chunk):
    part = left[i:i + args.chunk]
    res = model.decide_batch([{"state": first[k], "questions": QUESTION} for k in part])
    p = [r["answers"]["news"]["noul"] if isinstance(r, dict) else float("nan") for r in res]
    done = pd.concat([done, pd.DataFrame({"key": part, "p_news": p})], ignore_index=True)
    part_file = out.with_name(out.name + ".part")
    done.to_parquet(part_file, index=False)
    part_file.replace(out)
    rate = (i + len(part)) / (time.time() - t)
    print(f"scored {i + len(part)}/{len(left)}, {rate:.1f} sentences/s, about {(len(left) - i - len(part)) / rate / 60:.0f} min left", flush=True)
