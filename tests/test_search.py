import math

import numpy as np

from src.search import BM25, quantize, rrf, words


def test_words_lowercases_and_drops_stopwords():
    assert words("The Cat, and THE dog's 2 toys") == ["cat", "dog", "s", "2", "toys"]


def test_bm25_matches_hand_computation():
    # n = 3 documents, "cat" in 2 of them: idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln 1.6.
    # Lengths 2, 3, 1 (average 2); k1 = 1.2, b = 0.75.
    bm = BM25(["cat dog", "cat cat mouse", "bird"])
    idf = math.log(1.6)
    norm0 = 1 + 1.2 * (0.25 + 0.75 * 2 / 2)
    norm1 = 2 + 1.2 * (0.25 + 0.75 * 3 / 2)
    expected = [idf * 1 * 2.2 / norm0, idf * 2 * 2.2 / norm1, 0.0]
    assert np.allclose(bm.scores("cat"), expected)


def test_bm25_ignores_unknown_and_repeated_query_words():
    bm = BM25(["alpha beta", "beta gamma"])
    assert np.allclose(bm.scores("beta beta zeta"), bm.scores("beta"))


def test_int8_quantization_round_trip():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(50, 384)).astype(np.float32)
    q, scale = quantize(v)
    assert q.dtype == np.int8 and np.abs(q).max() == 127
    assert np.abs(q * scale - v).max() <= scale / 2 + 1e-6


def test_rrf_rewards_agreement():
    a = np.array([3.0, 2.0, 1.0])  # ranks 0 > 1 > 2
    b = np.array([1.0, 3.0, 2.0])  # ranks 1 > 2 > 0
    fused = rrf([a, b], k=60)
    assert np.allclose(fused, [1 / 61 + 1 / 63, 1 / 62 + 1 / 61, 1 / 63 + 1 / 62])
    assert fused.argmax() == 1  # high in both lists beats first in one
