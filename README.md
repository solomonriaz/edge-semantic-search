# edge-semantic-search

[![tests](https://github.com/solomonriaz/edge-semantic-search/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/edge-semantic-search/actions/workflows/tests.yml)

Semantic search that runs in a Cloudflare Worker, and a measured answer to
whether it beats keyword search. Queries are embedded with
`bge-small-en-v1.5` through Workers AI, then ranked inside the Worker
against an int8 index shipped with the code. There is no vector database
to run.

The included index covers a portfolio (projects and case studies). The
evaluation runs on SciFact, a public benchmark with graded relevance, so
the numbers mean something.

## Results on SciFact

From `metrics.json`, written by `python evaluate.py`. 5,183 scientific
abstracts, 300 test queries (BEIR's test split).

| Method | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| BM25 (keyword) | 0.664 | 0.886 | 0.632 |
| bge-small, float32 | 0.706 | 0.943 | 0.673 |
| bge-small, int8 (what the Worker stores) | 0.706 | 0.943 | 0.673 |
| Hybrid: BM25 + bge-small, reciprocal rank fusion | 0.706 | **0.962** | 0.673 |

- **Embeddings beat keywords.** Dense retrieval is 6% better on nDCG@10 and
  finds 94% of relevant abstracts in its top 100, against 89% for BM25.
- **Int8 is free here.** Storing vectors as int8 cuts the index from 7.96
  MB to 1.99 MB with no measurable loss (the tiny gain is noise).
- **Hybrid helps recall only.** Fusing BM25 with embeddings raises
  Recall@100 to 0.962 but leaves the top 10 unchanged. That is worth it
  when a re-ranker or a person reads further down the list.

Encoding the 5,183 abstracts took 65 seconds on an Apple M4.

## How it works

- `src/search.py` has BM25 (Okapi, k1 1.2, b 0.75, written from scratch),
  int8 quantization, and reciprocal rank fusion.
- `build_index.py` embeds `corpus/portfolio.jsonl`, quantizes it and
  writes `worker/src/index-data.json`.
- `worker/src/index.ts` embeds the query with Workers AI. It adds the query
  prefix BGE models expect and ranks by cosine similarity in
  `worker/src/rank.ts`.
- `worker/test/rank.test.mjs` checks that the TypeScript ranking returns
  the same top 3 as Python for the same query vectors.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pytest && pytest -q   # unit tests, no data needed
python scripts/download.py   # SciFact into data/
python evaluate.py           # metrics.json
python build_index.py        # rebuild the portfolio index
node --test worker/test/rank.test.mjs
```

To serve it from your own Cloudflare account (Workers AI required):

```bash
cd worker && npm install && npx wrangler deploy
curl "https://edge-semantic-search.<your-subdomain>.workers.dev/?q=detecting+bots"
```

## Limitations

- **One benchmark.** SciFact is scientific claims against abstracts.
  Other domains rank differently, and BM25 is often stronger on short,
  keyword-heavy queries.
- **The Worker's query embedding is not tested end to end.** The tests use
  query vectors from the local copy of `bge-small-en-v1.5`. The Workers AI
  model is meant to be the same, but that was not verified by calling it.
- **Brute force.** Every query is scored against every document. That is
  fine for hundreds or a few thousand documents, not for millions.
- **The portfolio index is tiny.** Ten documents show how it works, not
  how good it is. The SciFact numbers carry the evaluation.

## Data and model

- [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020),
  via the [BEIR](https://github.com/beir-cellar/beir) benchmark, CC BY-NC
  2.0. Downloaded by `scripts/download.py`, not included here.
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
  MIT.

## License

MIT, for the code in this repository.
