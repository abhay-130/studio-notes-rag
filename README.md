# Studio Notes Hybrid RAG

An original, tenant-aware retrieval-augmented generation demo for architecture
studio notes, urban-planning guidance, and research digests. Created by **Abhay
Kishor** (IIT Roorkee) · [abhaykishor.me](https://abhaykishor.me).

## Retrieval pipeline

```text
Ingest -> Structure-Aware Chunker -> pgvector + tsvector -> RRF -> Reranker -> Cited Stream
```

The Markdown chunker preserves section context and keeps tables intact. Retrieval
combines cosine similarity and BM25-style term scoring with reciprocal-rank
fusion, then applies a lightweight term-overlap reranking pass. Every candidate
is filtered by `workspace_id` before ranking.

The API ships with an in-memory reference backend and seeded notes for
`studio_barch` and `urban_lab`, so it runs locally without a database or API key.
`db/schema.sql` provides the PostgreSQL/pgvector persistence schema. For a
production deployment, persist ingested chunks there and replace the reference
store with tenant-scoped SQL using the same scoring contract. The local demo
uses deterministic feature-hash embeddings; these are suitable for reproducible
offline evaluation, not a substitute for a trained embedding model.

## Evaluation

Run the labelled 12-question suite:

```bash
python -m eval.run_eval
```

The harness reports Recall@3 and MRR for 30-word fixed-size dense retrieval
against structure-aware hybrid RRF. Fixed-size windows retain their source
chunk labels so both strategies are measured against the same ground truth.
Results are reproducible for the bundled seed corpus.

| Retrieval strategy | Recall@3 | MRR |
|---|---:|---:|
| Fixed-Size + Dense | 1.000 | 0.958 |
| Structure-Aware + Hybrid RRF | 1.000 | 1.000 |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Check `GET /health`, then query the seeded corpus:

```bash
curl -s http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"workspace_id":"studio_barch","question":"How is daylight managed in the studio?"}'
```

Stream Server-Sent Events by setting `Accept: text/event-stream`:

```bash
curl -N http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d '{"workspace_id":"urban_lab","question":"How should the station catchment be mapped?"}'
```

Without `GEMINI_API_KEY`, answers use a deterministic cited excerpt from the
best matching chunk. Set `GEMINI_API_KEY` to enable Gemini-generated answers;
provider errors are surfaced in SSE as a warning before a deterministic
fallback, while non-streaming requests return an explicit `502`.

Ingest Markdown with:

```bash
curl -s http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"workspace_id":"studio_barch","doc_title":"Design Review","markdown":"# Egress\nReview stair widths with the project code consultant."}'
```

`POST /query` accepts `workspace_id`, `question`, and optional `top_k` (1–20).
Responses include chunk IDs and document/section citation metadata. Tenant IDs
are required for both ingestion and querying; there is no cross-workspace search.

## Tests

```bash
pytest
python -m eval.run_eval
```

## Project layout

```text
app/          Chunking, retrieval, and FastAPI API
db/           PostgreSQL + pgvector schema
eval/         Golden questions and retrieval metrics
tests/        Chunking, fusion, isolation, and API contract tests
```
