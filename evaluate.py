"""Compare keyword, dense and hybrid retrieval on SciFact (BEIR test split).

    python scripts/download.py && python evaluate.py

Writes metrics.json; every number in the README comes from it.
"""

import csv
import json
import math
import pathlib
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from src.search import BM25, MODEL, QUERY_PREFIX, quantize, rrf

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data" / "scifact"


def load():
    docs = [json.loads(line) for line in open(DATA / "corpus.jsonl")]
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(DATA / "queries.jsonl"))}
    qrels: dict[str, set[str]] = {}
    with open(DATA / "qrels" / "test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return docs, {q: queries[q] for q in qrels}, qrels


def evaluate(score_rows, doc_ids, qrels, qids) -> dict:
    ndcg, recall, mrr = [], [], []
    for qid, scores in zip(qids, score_rows):
        rel = qrels[qid]
        top = np.argsort(-scores)[:100]
        hits = [doc_ids[i] in rel for i in top]
        dcg = sum(1 / math.log2(r + 2) for r, h in enumerate(hits[:10]) if h)
        ideal = sum(1 / math.log2(r + 2) for r in range(min(len(rel), 10)))
        ndcg.append(dcg / ideal)
        recall.append(sum(hits) / len(rel))
        first = next((r for r, h in enumerate(hits[:10]) if h), None)
        mrr.append(0 if first is None else 1 / (first + 1))
    return {
        "ndcg@10": round(float(np.mean(ndcg)), 4),
        "recall@100": round(float(np.mean(recall)), 4),
        "mrr@10": round(float(np.mean(mrr)), 4),
    }


def main() -> None:
    docs, queries, qrels = load()
    doc_ids = [d["_id"] for d in docs]
    texts = [(d["title"] + ". " + d["text"]).strip() for d in docs]
    qids = list(queries)

    bm25 = BM25(texts)
    keyword = [bm25.scores(queries[q]) for q in qids]

    model = SentenceTransformer(MODEL)
    start = time.perf_counter()
    doc_vecs = model.encode(texts, batch_size=64, normalize_embeddings=True)
    encode_seconds = time.perf_counter() - start
    q_vecs = model.encode([QUERY_PREFIX + queries[q] for q in qids], normalize_embeddings=True)
    dense = list(q_vecs @ doc_vecs.T)

    q8, scale = quantize(doc_vecs)
    dense_int8 = list(q_vecs @ (q8.astype(np.float32) * scale).T)

    metrics = {
        "data": {"documents": len(docs), "test_queries": len(qids), "model": MODEL},
        "bm25": evaluate(keyword, doc_ids, qrels, qids),
        "dense_float32": evaluate(dense, doc_ids, qrels, qids),
        "dense_int8": evaluate(dense_int8, doc_ids, qrels, qids),
        "hybrid_rrf": evaluate(
            [rrf([k, d]) for k, d in zip(keyword, dense)], doc_ids, qrels, qids
        ),
        "index_size_mb": {
            "float32": round(doc_vecs.astype(np.float32).nbytes / 1e6, 2),
            "int8": round(q8.nbytes / 1e6, 2),
        },
        "encode_corpus_seconds": round(encode_seconds, 1),
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
