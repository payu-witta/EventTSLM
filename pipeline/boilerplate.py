"""Strip boilerplate sentences from earnings releases before they are encoded.

A sentence is boilerplate when the same company printed it word for word in one of its last few
releases (its own template), or when many companies print it (shared legal text). Numbers stay in the
comparison, so a sentence whose figures changed is still news and is kept.

An optional Naive Bayes model, trained on those exact-match labels, also cuts reworded boilerplate.
"""
import re
from collections import Counter, defaultdict, deque

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

SPLIT = re.compile(r"(?<=[.!?])\s+")
SPACE = re.compile(r"\s+")
# a period after these does not end a sentence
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


def fit_shared(docs, min_tickers):
    """Sentences printed by at least min_tickers companies; docs are (ticker, text) pairs from the train period only."""
    seen = defaultdict(set)
    for ticker, text in docs:
        for k in {key(s) for s in sentences(text)}:
            seen[k].add(ticker)
    return {k for k, tickers in seen.items() if len(tickers) >= min_tickers}


def walk(releases, lookback):
    """Releases in time order per company, each with its sentences and whether each one repeats the company's recent releases.

    Yields (input index, position in the company's history, sentences, repeated flags).
    """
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
    """(ticker, sentence, label) rows for Naive Bayes, label 1 when the own-template rule cut the sentence.

    A company's first lookback releases are left out, since the rule had no history to judge them by.
    """
    return [(releases[i][0], s, int(r)) for i, pos, sents, rep in walk(releases, lookback) if pos >= lookback for s, r in zip(sents, rep)]


class NB:
    """Multinomial Naive Bayes on word and word-pair counts, numbers folded to #.

    Only tokens used by at least min_companies companies are kept, so a company's own name cannot mark its text as boilerplate.
    """

    def __init__(self, alpha=1.0, min_companies=10, min_sentences=5):
        self.alpha, self.min_companies, self.min_sentences = alpha, min_companies, min_sentences

    @staticmethod
    def prep(sents):
        return [NUM.sub("#", key(s)) for s in sents]

    def fit(self, tickers, sents, labels):
        cv = CountVectorizer(ngram_range=(1, 2), token_pattern=r"[a-z]+|#", min_df=self.min_sentences)
        X = cv.fit_transform(self.prep(sents))
        names, idx = np.unique(np.asarray(tickers), return_inverse=True)
        T = sparse.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(len(names), len(idx)))
        companies = np.asarray(((T @ (X > 0)) > 0).sum(axis=0)).ravel()
        vocab = cv.get_feature_names_out()[companies >= self.min_companies]
        self.cv = CountVectorizer(ngram_range=(1, 2), token_pattern=r"[a-z]+|#", vocabulary=vocab)
        self.model = MultinomialNB(alpha=self.alpha).fit(self.cv.transform(self.prep(sents)), np.asarray(labels))
        return self

    def proba(self, sents):
        """P(boilerplate) for each sentence, from the prior log-odds plus the average token's log-likelihood ratio.

        Plain Naive Bayes sums the ratio over every token, which pushes long sentences to 0 or 1; the average keeps
        a sentence's score on the same scale whatever its length. A sentence with no known tokens gets the prior.
        """
        if not sents:
            return np.zeros(0)
        X = self.cv.transform(self.prep(sents))
        b, n = list(self.model.classes_).index(1), list(self.model.classes_).index(0)
        d = self.model.feature_log_prob_[b] - self.model.feature_log_prob_[n]
        prior = self.model.class_log_prior_[b] - self.model.class_log_prior_[n]
        tokens = np.asarray(X.sum(axis=1)).ravel()
        mean = np.divide(X @ d, tokens, out=np.zeros(len(sents)), where=tokens > 0)
        return 1 / (1 + np.exp(-(prior + mean)))

    def tokens(self, n=15):
        """The n tokens leaning hardest toward boilerplate and toward news, by log P(token | boilerplate) - log P(token | news)."""
        lp = self.model.feature_log_prob_
        d = lp[list(self.model.classes_).index(1)] - lp[list(self.model.classes_).index(0)]
        names, o = self.cv.get_feature_names_out(), np.argsort(d)
        return [(names[j], d[j]) for j in o[::-1][:n]], [(names[j], d[j]) for j in o[:n]]


def strip(releases, shared=frozenset(), lookback=4, min_keep=0.2, nb=None, threshold=0.9):
    """Clean (ticker, when, text) releases; returns texts and per-release stats in input order.

    A release is only compared with the same company's earlier releases, so nothing later leaks in.
    With nb, a sentence both rules kept is still cut when nb gives it P(boilerplate) >= threshold and it holds no number.
    When less than min_keep of a release would survive, the release is kept whole.
    """
    texts, stats = [None] * len(releases), [None] * len(releases)
    for i, _, sents, rep in walk(releases, lookback):
        text = releases[i][2]
        kept, own, common, model = [], 0, 0, 0
        for s, r in zip(sents, rep):
            if r:
                own += len(s)
            elif key(s) in shared:
                common += len(s)
            else:
                kept.append(s)
        if nb is not None and kept:
            # figures carry the results, so the model never cuts a sentence holding a number
            p = nb.proba(kept)
            drop = [q >= threshold and not NUM.search(s) for s, q in zip(kept, p)]
            model = sum(len(s) for s, x in zip(kept, drop) if x)
            kept = [s for s, x in zip(kept, drop) if not x]
        cleaned = " ".join(kept)
        fallback = len(cleaned) < min_keep * len(text)
        texts[i] = text if fallback else cleaned
        stats[i] = {"chars_before": len(text), "chars_after": len(texts[i]), "cut_own": own, "cut_shared": common, "cut_nb": model, "fallback": fallback}
    return texts, stats
