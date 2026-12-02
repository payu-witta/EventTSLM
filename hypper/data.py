import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch import from_numpy
from torch.utils.data import DataLoader, Dataset


class Examples(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, seq, pred, _, seq_scaled, pred_scaled = self.rows[i]
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        return text, seq.T, pred.T, seq_scaled.T, pred_scaled.T


def make_loader(rows, batch_size, num_workers=15):
    ds = Examples(rows)
    return ds, DataLoader(ds, batch_size=batch_size, num_workers=num_workers)


def locate(date, dates):
    i, j = 0, len(dates) - 1
    while i <= j:
        mid = (i + j) // 2
        if mid >= len(dates) - 1:
            break
        if dates[mid] <= date < dates[mid + 1]:
            return mid
        # not elif, both fire where dates go backwards
        if date < dates[mid]:
            j = mid - 1
        if date >= dates[mid + 1]:
            i = mid + 1
    return -1


class EventSet:
    def __init__(self, seq_len, pred_len, event_id=0, series_id="SP500", shuffle=False, batch_size=32, event_dir="data/event", series_dir="data/series", split_by_time=False):
        folders = []
        for t in os.listdir(event_dir):
            type_dir = os.path.join(event_dir, t)
            if os.path.isdir(type_dir):
                for d in os.listdir(type_dir):
                    folder = os.path.join(type_dir, d)
                    if os.path.isdir(folder):
                        folders.append(folder)

        name = next((f for f in os.listdir(series_dir) if f.split(".")[0] == series_id), None)
        if name is None:
            print("No time series data found")
            sys.exit(0)
        df = pd.read_csv(os.path.join(series_dir, name))
        dates = df["date_int"].tolist()
        feats = df.drop(columns=["date", "date_int"])

        clock = "1400005" if event_id == 4 else "083000"
        events = []
        for folder in folders:
            for f in os.listdir(folder):
                if f.endswith("txt_full_summary.txt"):
                    date = f.split(".")[0] + clock
                    if dates[0] < int(date) < dates[-1]:
                        events.append([date, os.path.join(folder, f), folder.split("/")[2]])

        if len(events) < 10:
            print("Not enough event data found")
            sys.exit(0)

        if split_by_time:
            events.sort(key=lambda e: int(e[0]))

        rows = []
        for date, path, event_type in events:
            k = locate(int(date), dates)
            if k < seq_len - 1 or k + pred_len - 1 > len(dates):
                continue
            seq = from_numpy(feats.iloc[k - seq_len + 1:k + 1].to_numpy())
            pred = from_numpy(feats.iloc[k + 1:k + pred_len + 1].to_numpy())
            rows.append([path, seq, pred, event_type])

        if shuffle and not split_by_time:
            random.shuffle(rows)

        self.d = feats.shape[1]
        n = len(rows)
        a = int(0.6 * n)
        # 0.6 + 0.2 is not 0.8 in floats, keep it
        b = int((0.6 + 0.2) * n)

        train = rows[:a]
        self.scaler = StandardScaler()
        self.scaler.fit(np.concatenate([r[1].numpy() for r in train] + [r[2].numpy() for r in train], axis=0))
        for r in rows:
            r.append(from_numpy(self.scaler.transform(r[1])))
            r.append(from_numpy(self.scaler.transform(r[2])))

        self.train_set, self.train_loader = make_loader(rows[:a], batch_size)
        self.test_set, self.test_loader = make_loader(rows[a:b], batch_size)
        self.vali_set, self.vali_loader = make_loader(rows[b:], batch_size)
        mode = "by time (6:2:2)" if split_by_time else f"by index (6:2:2, shuffle={shuffle})"
        print(f"Data Loaded: TRAIN: {len(self.train_set)}, VALI: {len(self.vali_set)}, TEST: {len(self.test_set)} [split: {mode}]")
