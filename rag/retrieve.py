"""BM25 keyword retrieval, written out in full (no search library) so it can be explained.

BM25 scores a chunk higher when it contains the query's words, especially rare words,
with diminishing returns for repeats and a penalty for very long chunks.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .corpus import Chunk

STOPWORDS = set("""a an and are as at be by can do does for from has have how i if in is it its
my of on or so that the their there this to was what when where which who will with you your
me we our they them any must shall may""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # Index the title too: "Obligations of landlords" is often the best match.
        self.docs = [Counter(tokenize(f"{c.title} {c.text}")) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def score(self, query_terms: list[str], i: int) -> float:
        doc, length = self.docs[i], self.lengths[i]
        s = 0.0
        for t in query_terms:
            tf = doc.get(t, 0)
            if tf:
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                s += self.idf[t] * tf * (self.k1 + 1) / norm
        return s

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        scored = [(self.chunks[i], self.score(terms, i)) for i in range(len(self.chunks))]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(c, s) for c, s in scored[:k] if s > 0]
