"""Embed corpus/portfolio.jsonl into the int8 index the Worker serves.

    python build_index.py

Also writes worker/test/fixture.json: a few queries embedded here, with
the ranking the Worker must reproduce from those same vectors.
"""

import base64
import json
import pathlib

import numpy as np
from sentence_transformers import SentenceTransformer

from src.search import MODEL, QUERY_PREFIX, quantize

ROOT = pathlib.Path(__file__).resolve().parent
QUERIES = [
    "machine learning at the edge",
    "detecting bots",
    "a website for a construction company",
    "native Mac app",
]


def main() -> None:
    docs = [json.loads(line) for line in open(ROOT / "corpus" / "portfolio.jsonl")]
    model = SentenceTransformer(MODEL)
    vecs = model.encode([d["title"] + ". " + d["text"] for d in docs], normalize_embeddings=True)
    q8, scale = quantize(vecs)
    index = {
        "model": "@cf/baai/bge-small-en-v1.5",
        "dims": int(vecs.shape[1]),
        "scale": scale,
        "vectors_int8_base64": base64.b64encode(q8.tobytes()).decode(),
        "docs": [{k: d[k] for k in ("id", "title", "url", "text")} for d in docs],
    }
    (ROOT / "worker" / "src" / "index-data.json").write_text(json.dumps(index, ensure_ascii=False))

    qv = model.encode([QUERY_PREFIX + q for q in QUERIES], normalize_embeddings=True)
    scores = qv @ (q8.astype(np.float32) * scale).T
    fixture = [
        {"query": q, "vector": v.round(6).tolist(), "top3": [docs[i]["id"] for i in np.argsort(-s)[:3]]}
        for q, v, s in zip(QUERIES, qv, scores)
    ]
    (ROOT / "worker" / "test" / "fixture.json").write_text(json.dumps(fixture, indent=1))
    for f in fixture:
        print(f"{f['query']!r:45} -> {f['top3']}")


if __name__ == "__main__":
    main()
