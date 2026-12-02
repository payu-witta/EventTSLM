import json
import os
import platform
import random
import sys
import time
import warnings

import numpy as np
import torch

from hypper.data import EventSet


def add_args(p):
    p.add_argument("--seq-len", type=int, default=35)
    p.add_argument("--pred-len", type=int, default=35)
    p.add_argument("--event-id", type=int, default=0)
    p.add_argument("--series-id", default="SP500", help="Series csv basename under the series directory.")
    p.add_argument("--event-dir", default="data/event")
    p.add_argument("--series-dir", default="data/series")
    p.add_argument("--bert-model", default="FacebookAI/roberta-base")
    p.add_argument("--gpt-model", default="openai-community/gpt2")
    p.add_argument("--moment-model", default="AutonLab/MOMENT-1-large")
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--window", type=int, default=500, help="Text encoder window size.")
    p.add_argument("--stride", type=int, default=400, help="Text encoder stride.")
    p.add_argument("--shuffle", action="store_true", help="Shuffle samples before the 6:2:2 split.")
    p.add_argument("--split-by-time", action="store_true", help="Chronological 6:2:2 train/test/validation split.")
    p.add_argument("--order", choices=("zip", "sorted", "native"), default="zip", help="Directory listing order, which fixes the positional split.")
    p.add_argument("--seed", type=int)
    p.add_argument("--no-text", action="store_true", help="Forecast from the series alone.")


def set_order(order):
    if order == "native":
        return
    raw = os.listdir
    if order == "sorted":
        os.listdir = lambda p=".": sorted(raw(p))
        return
    root = os.path.dirname(os.path.realpath("data/event"))
    with open(os.path.join(root, "zip_order.json")) as f:
        zipped = json.load(f)
    ranks = {}

    def by_zip(p="."):
        kids = raw(p)
        rel = os.path.relpath(os.path.realpath(p), root).replace(os.sep, "/")
        if rel not in zipped:
            return kids
        if rel not in ranks:
            ranks[rel] = {k: i for i, k in enumerate(zipped[rel])}
        return sorted(kids, key=ranks[rel].__getitem__)

    os.listdir = by_zip


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def env_info():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": gpu, "host": platform.node(), "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}


def load_data(args):
    return EventSet(args.seq_len, args.pred_len, event_id=args.event_id, series_id=args.series_id, shuffle=args.shuffle, batch_size=args.batch_size, event_dir=args.event_dir, series_dir=args.series_dir, split_by_time=args.split_by_time)


def setup(args):
    # lazy so analyze.py runs without the model libraries
    from hypper.model import HYPPER

    warnings.simplefilter("ignore")
    torch.autograd.set_detect_anomaly(True)
    set_order(args.order)
    if args.seed is not None:
        seed_all(args.seed)
    data = load_data(args)
    model = HYPPER(args.bert_model, args.moment_model, args.gpt_model, args.seq_len, args.pred_len, data.d, args.window, args.stride, no_text=args.no_text)
    return data, model
