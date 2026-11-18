import re
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from pipeline.earnings import sha

SPLIT = re.compile(r"(?<=[.!?])\s+")
SPACE = re.compile(r"\s+")
ABBREV = re.compile(r"(?:\b(?:[A-Za-z]\.){2,}|\b(?:Inc|Corp|Co|Ltd|No|vs|Mr|Ms|Dr|St|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|approx|Int'l)\.)$")
NUM = re.compile(r"\d+(?:[.,]\d+)*")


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


def walk(releases, lookback):
    order = sorted(range(len(releases)), key=lambda i: (releases[i][0], releases[i][1], i))
    history, seen = defaultdict(lambda: deque(maxlen=lookback)), Counter()
    for i in order:
        ticker = releases[i][0]
        recent = set().union(*history[ticker])
        sents = sentences(releases[i][2])
        keys = [key(s) for s in sents]
        yield i, seen[ticker], sents, [k in recent for k in keys]
        seen[ticker] += 1
        history[ticker].append(set(keys))


def labeled(releases, lookback):
    return [(releases[i][0], s, int(r)) for i, pos, sents, rep in walk(releases, lookback) if pos >= lookback for s, r in zip(sents, rep)]


class NB:
    def __init__(self, alpha=1.0, min_companies=10, min_sentences=5):
        self.alpha, self.min_companies, self.min_sentences = alpha, min_companies, min_sentences

    @staticmethod
    def prep(sents):
        return [NUM.sub("#", key(s)) for s in sents]

    def fit(self, tickers, sents, labels):
        if set(labels) != {0, 1}:
            raise ValueError("naive bayes needs both repeated and new sentences to train on")
        cv = CountVectorizer(ngram_range=(1, 2), token_pattern=r"[a-z]+|#", min_df=self.min_sentences)
        X = cv.fit_transform(self.prep(sents))
        names, idx = np.unique(np.asarray(tickers), return_inverse=True)
        T = sparse.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(len(names), len(idx)))
        companies = np.asarray(((T @ (X > 0)) > 0).sum(axis=0)).ravel()
        vocab = cv.get_feature_names_out()[companies >= self.min_companies]
        if not len(vocab):
            raise ValueError(f"no token is used by {self.min_companies} companies")
        self.cv = CountVectorizer(ngram_range=(1, 2), token_pattern=r"[a-z]+|#", vocabulary=vocab)
        self.model = MultinomialNB(alpha=self.alpha).fit(self.cv.transform(self.prep(sents)), np.asarray(labels))
        return self

    def proba(self, sents):
        if not sents:
            return np.zeros(0)
        X = self.cv.transform(self.prep(sents))
        b, n = list(self.model.classes_).index(1), list(self.model.classes_).index(0)
        d = self.model.feature_log_prob_[b] - self.model.feature_log_prob_[n]
        prior = self.model.class_log_prior_[b] - self.model.class_log_prior_[n]
        tokens = np.asarray(X.sum(axis=1)).ravel()
        # mean, not sum, or long sentences saturate at 0 or 1
        mean = np.divide(X @ d, tokens, out=np.zeros(len(sents)), where=tokens > 0)
        return 1 / (1 + np.exp(-(prior + mean)))


def strip(releases, lookback=4, min_keep=0.2, nb=None, threshold=0.7):
    texts, stats = [None] * len(releases), [None] * len(releases)
    for i, _, sents, rep in walk(releases, lookback):
        text = releases[i][2]
        kept = [s for s, r in zip(sents, rep) if not r]
        own, model = sum(len(s) for s, r in zip(sents, rep) if r), 0
        if nb is not None and kept:
            p = nb.proba(kept)
            drop = [q >= threshold and not NUM.search(s) for s, q in zip(kept, p)]
            model = sum(len(s) for s, x in zip(kept, drop) if x)
            kept = [s for s, x in zip(kept, drop) if not x]
        cleaned = " ".join(kept)
        fallback = len(cleaned) < min_keep * len(text)
        texts[i] = text if fallback else cleaned
        stats[i] = {"chars_before": len(text), "chars_after": len(texts[i]), "cut_own": own, "cut_nb": model, "fallback": fallback}
    return texts, stats


def clean_cohort(fl, texts, bp, train_end):
    fl = fl.copy()
    live = fl.index[fl.source != "missing"]
    rel = [(fl.at[i, "ticker"], fl.at[i, "available_at"], texts[fl.at[i, "sha"]]) for i in live]
    nb, o = None, bp.get("nb")
    if o:
        end = pd.Timestamp(train_end, tz=fl["origin"].dt.tz)
        rows = labeled([r for r, when in zip(rel, fl.loc[live, "origin"]) if when <= end], bp["lookback"])
        nb = NB(o["alpha"], o["min_companies"], o["min_sentences"]).fit([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])
    clean, stats = strip(rel, bp["lookback"], bp["min_keep"], nb, o["threshold"] if o else 1.0)
    fl["raw_sha"] = fl["sha"]
    fl.loc[live, "sha"] = [sha(c) for c in clean]
    fl.loc[live, "chars"] = [len(c) for c in clean]
    texts = {**{h: texts[h] for h in fl.loc[fl.source == "missing", "sha"]}, **dict(zip(fl.loc[live, "sha"], clean))}
    before = sum(s["chars_before"] for s in stats)
    audit = {"settings": bp, "chars_before": before, "chars_after": sum(s["chars_after"] for s in stats), "cut_own_share": sum(s["cut_own"] for s in stats) / before,
             "cut_nb_share": sum(s["cut_nb"] for s in stats) / before, "fallback_releases": sum(s["fallback"] for s in stats)}
    return fl, texts, audit
