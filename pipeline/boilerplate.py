"""Strip boilerplate sentences from earnings releases before they are encoded.

A sentence is boilerplate when the same company printed it word for word in one of its last few
releases (its own template), or when many companies print it (shared legal text). Numbers stay in the
comparison, so a sentence whose figures changed is still news and is kept.
"""
import re
from collections import defaultdict, deque

SPLIT = re.compile(r"(?<=[.!?])\s+")
SPACE = re.compile(r"\s+")
# a period after these does not end a sentence
ABBREV = re.compile(r"(?:\b(?:[A-Za-z]\.){2,}|\b(?:Inc|Corp|Co|Ltd|No|vs|Mr|Ms|Dr|St|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|approx|Int'l)\.)$")


def sentences(text):
    out = []
    for piece in SPLIT.split(text.strip()):
        if out and ABBREV.search(out[-1]):
            out[-1] += " " + piece
        elif piece:
            out.append(piece)
    return out


def key(sentence):
    return SPACE.sub(" ", sentence.lower()).strip()


def fit_shared(docs, min_tickers):
    """Sentences printed by at least min_tickers companies; docs are (ticker, text) pairs from the train period only."""
    seen = defaultdict(set)
    for ticker, text in docs:
        for k in {key(s) for s in sentences(text)}:
            seen[k].add(ticker)
    return {k for k, tickers in seen.items() if len(tickers) >= min_tickers}


def strip(releases, shared=frozenset(), lookback=4, min_keep=0.2):
    """Clean (ticker, when, text) releases; returns texts and per-release stats in input order.

    A release is only compared with the same company's earlier releases, so nothing later leaks in.
    When less than min_keep of a release would survive, the release is kept whole.
    """
    order = sorted(range(len(releases)), key=lambda i: (releases[i][0], releases[i][1], i))
    history = defaultdict(lambda: deque(maxlen=lookback))
    texts, stats = [None] * len(releases), [None] * len(releases)
    for i in order:
        ticker, _, text = releases[i]
        recent = set().union(*history[ticker])
        kept, keys, own, common = [], [], 0, 0
        for s in sentences(text):
            k = key(s)
            keys.append(k)
            if k in recent:
                own += len(s)
            elif k in shared:
                common += len(s)
            else:
                kept.append(s)
        cleaned = " ".join(kept)
        fallback = len(cleaned) < min_keep * len(text)
        texts[i] = text if fallback else cleaned
        stats[i] = {"chars_before": len(text), "chars_after": len(texts[i]), "cut_own": own, "cut_shared": common, "fallback": fallback}
        history[ticker].append(set(keys))
    return texts, stats
