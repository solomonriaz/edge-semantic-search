"""BM25, dense retrieval with bge-small-en-v1.5, and their fusion."""

import math
import re
from collections import Counter

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
# BGE models expect this prefix on queries (not on documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were which with".split()
)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    """Okapi BM25 with the common defaults k1=1.2, b=0.75."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(words(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.avg = self.len.mean()
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, t in enumerate(self.tf):
            for w in t:
                self.postings.setdefault(w, []).append(i)

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for w in set(words(query)):
            for i in self.postings.get(w, []):
                f = self.tf[i][w]
                norm = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                out[i] += self.idf[w] * f * (self.k1 + 1) / norm
        return out


def quantize(vectors: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric int8 with one scale for the whole matrix."""
    scale = float(np.abs(vectors).max() / 127)
    return np.clip(np.round(vectors / scale), -127, 127).astype(np.int8), scale


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of several score arrays."""
    fused = np.zeros(len(rankings[0]))
    for scores in rankings:
        order = np.argsort(-scores)
        fused[order] += 1 / (k + np.arange(1, len(order) + 1))
    return fused
