# assistant-rag

[![CI](https://github.com/tnabil1/assistant-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/tnabil1/assistant-rag/actions/workflows/ci.yml)

Multilingual RAG assistant (French, Arabic, English) for the customer service of an online store. It answers customer questions from the store's documents, cites its sources with exact character offsets, and every design choice is backed by an evaluation set.

The documents describe **Biolia**, a fictional Moroccan store selling natural products. Ingestion relies on [docflow](https://github.com/tnabil1/docflow), my document pipeline, reused here as a versioned library.

## Results

Measured on 19 documents (with deliberate distractors), 28 retrieval questions and 19 generation cases. Full log: [`eval/RESULTATS.md`](eval/RESULTATS.md).

**Retrieval (top-1)**

| Configuration | hit@1 | MRR | Latency |
|---|---|---|---|
| Dense (multilingual-e5-small) | 0.82 | 0.89 | < 0.1 s |
| BM25 | 0.75 | 0.81 | < 0.1 s |
| Hybrid (RRF) | 0.82 | 0.87 | < 0.1 s |
| **Hybrid + reranker (bge-reranker-v2-m3)** | **0.96** | **0.98** | 2.0 s (CPU) |

**Generation (qwen2.5:3b, local)**

| Prompt | Correct answers | Cited | Right language |
|---|---|---|---|
| **v1** | **0.89** | 0.81 | **1.00** |
| v2, few-shot example | 0.74 | 0.94 | 0.74 |
| v3, mandatory citations | 0.63 | 1.00 | 0.89 |

## Architecture

```
Indexing:  documents ─► docflow (clean, deduplicate, chunk) ─► e5 embeddings ─► PostgreSQL + pgvector (HNSW)

Answering: question ─► hybrid search (pgvector + BM25, RRF) ─► cross-encoder reranker ─► LLM (Ollama) ─► answer + citations
```

| Module | Role |
|---|---|
| `indexation.py` | Incremental indexing: only new or changed documents are re-embedded |
| `stockage.py` | PostgreSQL schema, transactions, pgvector similarity search |
| `recherche.py`, `lexical.py` | Dense, BM25 and hybrid retrieval with Reciprocal Rank Fusion |
| `reranking.py` | Two-stage retrieval: 20 candidates, re-scored by a multilingual cross-encoder |
| `generation.py` | Versioned prompts, citation extraction and validation |
| `evaluation.py`, `eval_generation.py` | Retrieval metrics and answer checks (facts, citations, language, refusals) |
| `api.py` | FastAPI service with request validation and OpenAPI documentation |

## Quick start

Requirements: Docker.

```bash
docker compose up -d postgres ollama
docker compose exec ollama ollama pull qwen2.5:3b
docker compose run --rm api assistant-rag indexer --corpus /corpus
docker compose up -d api
```

Then open http://localhost:8000/docs, or:

```bash
curl -X POST http://localhost:8000/demander \
  -H "Content-Type: application/json" \
  -d '{"question": "How much does the beldi soap cost?"}'
```

The response contains the answer, the passages given to the model, their exact position in the source document, and which ones were cited.

## Development

```bash
uv sync
docker compose up -d postgres ollama
uv run assistant-rag indexer
uv run assistant-rag demander "Quel est le délai de livraison à Rabat ?"
uv run assistant-rag evaluer -k 1            # retrieval metrics
uv run assistant-rag evaluer-reponses        # generation metrics
uv run ruff check && uv run mypy src && uv run pytest
```

CI runs linting, strict type checking, unit tests, integration tests against a real PostgreSQL + pgvector service, and a Docker build.

## What I learned building it

- **Measure per segment, not only on average.** Hybrid search left the global hit@1 unchanged, but improved French (0.83 → 0.94) while degrading cross-lingual questions (0.80 → 0.60): BM25 has no shared words to exploit between Arabic questions and French documents. The reranker fixed both.
- **Make the evaluation hard enough.** With 9 documents, hit@3 was saturated at 1.00. Adding distractor documents (same product name, different facts) made the metrics informative.
- **Evaluate the evaluator.** Reading failures revealed false negatives: the Arabic conjunction « و » attached to words, and missing refusal markers. Fixing the checker moved Arabic accuracy from 0.40 to 0.80 without touching the system.
- **Beware of Goodhart's law.** Forcing citations in the prompt reached 100% citation rate while answers collapsed to « [1] ». The citation metric measured presence, not correctness; accuracy revealed the regression.
- **Small models copy few-shot examples.** A French example in the prompt was reproduced verbatim on unrelated questions and switched English answers to French.

## Known limitations and next steps

- One Arabic question is still answered with a contradiction by the 3B model, across all prompts. Next: evaluate a larger model or an API model with the same evaluation sets.
- The reranker score is a well-separated relevance probability; a threshold could refuse out-of-scope questions before calling the LLM.
- The citation check verifies that a passage is cited, not that it supports the claim.
- The API serializes requests with a lock (one database connection, CPU models). Production would use a connection pool, several workers and a GPU.
- The API loads the index at startup and must be restarted after re-indexing.
- Evaluation sets are small (28 and 19 items); they should grow from real customer questions.