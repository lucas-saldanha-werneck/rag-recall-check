"""Tiny BM25 retriever, standard library only."""
import math
import re
from collections import Counter

STOP = {"the", "a", "an", "of", "to", "and", "in", "for", "is", "are", "on", "we", "our", "do", "how", "what", "with", "it", "be", "as", "by", "at", "or"}


def tokenize(text, stem=False, stop=True):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if stop:
        toks = [t for t in toks if t not in STOP]
    if stem:
        toks = [_stem(t) for t in toks]
    return toks


def _stem(t):
    for suf in ("ing", "ed", "es", "s", "ly"):
        if len(t) > len(suf) + 2 and t.endswith(suf):
            return t[: -len(suf)]
    return t


class BM25:
    def __init__(self, docs, stem=False, stop=True, k1=1.5, b=0.75):
        """docs: dict id -> text."""
        self.stem, self.stop, self.k1, self.b = stem, stop, k1, b
        self.ids = list(docs)
        self.tf = [Counter(tokenize(docs[i], stem, stop)) for i in self.ids]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query, k=5):
        q = tokenize(query, self.stem, self.stop)
        scores = []
        for i, c in enumerate(self.tf):
            s = 0.0
            for t in q:
                f = c.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, self.ids[i]))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [(i, s) for s, i in scores[:k] if s > 0]
