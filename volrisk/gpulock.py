import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path("D:/tmp/gpu.lock")
LEDGER = ROOT / "DONOTCOMMIT" / "compute.tsv"
OWNER = "Scientist B"


def now():
    return datetime.now(timezone.utc)


@contextmanager
def gpu(job, minutes):
    t0 = now()
    lines = [OWNER, ROOT.as_posix(), str(os.getpid()), t0.isoformat(), (t0 + timedelta(minutes=minutes)).isoformat()]
    try:
        with open(LOCK, "x", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
    except FileExistsError:
        raise RuntimeError(LOCK.read_text(encoding="utf-8")) from None
    try:
        yield
    finally:
        t1 = now()
        held = LOCK.read_text(encoding="utf-8").splitlines() if LOCK.exists() else []
        if len(held) > 2 and held[2] == str(os.getpid()):
            LOCK.unlink()
        new = not LEDGER.exists()
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a", encoding="utf-8", newline="\n") as f:
            if new:
                f.write("start_utc\tend_utc\tminutes\tjob\n")
            f.write(f"{t0.isoformat()}\t{t1.isoformat()}\t{(t1 - t0).total_seconds() / 60:.1f}\t{job}\n")
