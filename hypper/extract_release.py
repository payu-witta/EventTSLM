import calendar
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

SERIES = "dataset/time-sersseries/"
EVENTS = "dataset/events/processed_events_and_counterfactuals/"

zpath, dest = sys.argv[1], Path(sys.argv[2])
z = zipfile.ZipFile(zpath)
order = {}
lines = []
n = 0
for i in z.infolist():
    name = i.filename
    if name.startswith(SERIES):
        rel = "series/" + name[len(SERIES):]
    elif name.startswith(EVENTS):
        rel = "event/" + name[len(EVENTS):]
    else:
        continue
    rel = rel.rstrip("/")
    if rel in ("series", "event") or os.path.basename(rel).startswith("._"):
        continue
    parent, child = os.path.split(rel)
    kids = order.setdefault(parent, [])
    if child not in kids:
        kids.append(child)
    out = dest / rel
    if i.is_dir():
        out.mkdir(parents=True, exist_ok=True)
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    data = z.read(i)
    out.write_bytes(data)
    t = calendar.timegm(i.date_time + (0, 0, 0))
    os.utime(out, (t, t))
    lines.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
    n += 1

(dest / "zip_order.json").write_text(json.dumps(order))
body = "\n".join(sorted(lines, key=lambda s: s.split("  ", 1)[1])) + "\n"
(dest / "manifest.sha256").write_bytes(body.encode())
print("files", n, "dirs with order", len(order))
print("manifest sha256", hashlib.sha256((dest / "manifest.sha256").read_bytes()).hexdigest())
print("zip_order sha256", hashlib.sha256((dest / "zip_order.json").read_bytes()).hexdigest())
