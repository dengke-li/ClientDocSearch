# Client Doc Search API

Interactive docs are served by the running service at **`/docs`** (Swagger UI)
and **`/redoc`**; the raw spec is at `/openapi.json` (a snapshot is committed at
[`docs/openapi.json`](openapi.json), regenerate it with `just openapi`).

All bodies are JSON. IDs are UUID strings. Errors use FastAPI's shape:

```json
{ "detail": "Client 0b9f… not found." }
```

Validation errors (`422`) return FastAPI's standard list of field errors in
`detail`.

## Endpoints

| Method | Path | Success | Errors |
|---|---|---|---|
| `POST` | `/clients` | `201` + `Location` | `409` duplicate email, `422` |
| `GET` | `/clients` | `200` | |
| `GET` | `/clients/{id}` | `200` | `404` |
| `POST` | `/clients/{id}/documents` | `201` + `Location` | `404` unknown client, `422` |
| `GET` | `/clients/{id}/documents` | `200` | `404` unknown client |
| `GET` | `/documents/{id}` | `200` | `404` |
| `GET` | `/documents/{id}/summary` | `200` | `404`; `503` LLM not configured or rate-limited; `502` / `504` LLM failed / timed out |
| `GET` | `/search` | `200` (empty list when nothing matches) | `422` |
| `GET` | `/health` | `200` | |

---

### `POST /clients`

| Field | Type | Required | Notes |
|---|---|---|---|
| `first_name` | string | yes | 1–100 chars, trimmed |
| `last_name` | string | yes | 1–100 chars, trimmed |
| `email` | string (email) | yes | unique, case-insensitive |
| `description` | string | no | ≤ 5000 chars |
| `social_links` | string[] | no | ≤ 20 items |

```bash
curl -X POST localhost:8000/clients -H 'Content-Type: application/json' -d '{
  "first_name": "John", "last_name": "Doe",
  "email": "john.doe@neviswealth.com",
  "description": "Entrepreneur relocating to Geneva."
}'
```

`201 Created`, `Location: /clients/{id}`:

```json
{
  "id": "0b9f2d5e-8f7e-4c1b-9a43-1f1c7e3c2a10",
  "first_name": "John",
  "last_name": "Doe",
  "email": "john.doe@neviswealth.com",
  "description": "Entrepreneur relocating to Geneva.",
  "social_links": []
}
```

### `POST /clients/{id}/documents`

| Field | Type | Required | Notes |
|---|---|---|---|
| `title` | string | yes | 1–300 chars |
| `content` | string | yes | 1–1,000,000 chars |

`201 Created`, `Location: /documents/{id}`:

```json
{
  "id": "5d1e0c7a-3b8e-4f5c-8d0e-2a6b9c1d4e7f",
  "client_id": "0b9f2d5e-8f7e-4c1b-9a43-1f1c7e3c2a10",
  "title": "Utility bill - March 2024",
  "content": "Electricity bill for 12 Rue du Lac, Geneva. Amount due: CHF 84.20.",
  "created_at": "2024-03-31T09:12:44.120Z"
}
```

### `GET /documents/{id}/summary`

A short summary written by a large language model: what kind of document it
is, whom it concerns and its key facts (dates, amounts, addresses,
identifiers), in 2–4 sentences.

```json
{
  "document_id": "5d1e…",
  "summary": "Electricity bill for 12 Rue du Lac, Geneva, issued to John Doe for March 2024; amount due CHF 84.20.",
  "model": "gpt-4o-mini",
  "created_at": "2026-12-03T10:15:02.481Z"
}
```

- **Requires an LLM endpoint** (`CLIENT_DOC_SEARCH_LLM_BASE_URL` and
  `CLIENT_DOC_SEARCH_LLM_MODEL`, see the README). Without one the endpoint
  returns `503` with a `detail` saying so; the rest of the API is unaffected.
- **Generated once.** The first request calls the LLM (a few seconds; longer
  for very long documents) and stores the result; later requests return the
  stored summary. Documents never change, so it never goes stale. Summaries are
  stored per model: changing `LLM_MODEL` generates new ones.
- **Long documents** are split into parts (~24,000 characters each, on sentence
  boundaries), each part is summarized, and the partial summaries are combined.
  That is about one LLM call per 12,000–24,000 characters, plus the combining
  calls.

| Status | When |
|---|---|
| `200` | Summary returned |
| `404` | Unknown document |
| `503` | No LLM endpoint configured; or the LLM is rate-limited (with `Retry-After` when the LLM sends one) |
| `502` | The LLM endpoint returned an error or a malformed reply |
| `504` | The LLM endpoint timed out (`CLIENT_DOC_SEARCH_LLM_TIMEOUT`, default 60 s) |

---|---|---|---|
| `sentences` | int | `3` | 1–10 |

```json
{ "document_id": "5d1e…", "summary": "Electricity bill for 12 Rue du Lac, Geneva." }
```

The summary is **extractive**: the document's most representative sentences
(by term frequency), in their original order, capped at 500 characters.

---

### `GET /search`

| Query | Type | Required | Notes |
|---|---|---|---|
| `q` | string | yes | 1–500 chars, not blank |
| `type` | `client` \| `document` | no | repeatable (`?type=client&type=document`); default both |
| `client_id` | string | no | only search this client's documents |
| `limit` | int | no | 1–100, default 20 |

Returns an array sorted by `score` (descending). Each item has a `type`
discriminator; the original response contract (an array of objects) is
extended with the matched entity, a relevance score and an explanation of why
it matched:

```json
[
  {
    "type": "client",
    "score": 1.0,
    "matched_fields": ["email"],
    "client": { "id": "…", "first_name": "John", "last_name": "Doe",
                "email": "john.doe@neviswealth.com", "description": "…",
                "social_links": [] }
  },
  {
    "type": "document",
    "score": 0.6125,
    "score_details": { "semantic": 0.0, "keyword": 0.0, "synonyms": 0.875 },
    "matched_terms": ["utility bill", "electricity bill"],
    "passage": "Electricity bill issued by SIG for 12 Rue du Lac, 1207 Geneva. …",
    "document": { "id": "…", "client_id": "…", "title": "Utility bill - March 2024",
                  "content": "…", "created_at": "…" }
  }
]
```

| Field | Present on | Meaning |
|---|---|---|
| `type` | all | `client` or `document` |
| `score` | all | relevance in `[0, 1]` |
| `matched_fields` | client | which of `name`, `email`, `description` matched |
| `score_details` | document | the three signals (each `[0, 1]`) combined into `score`, see below |
| `matched_terms` | document | query words found, plus related phrases (synonyms) found |
| `passage` | document | the part (chunk) of the document most similar to the query |

#### How clients are matched

Name, email and description are tokenized (lower-cased,
accents stripped, split on punctuation and camelCase). Each query term scores
its best match in any field:

| Match | Example (`john.doe@neviswealth.com`) | Score |
|---|---|---|
| exact token | `neviswealth` | 1.0 |
| prefix | `nevis` | 0.9 |
| substring | `wealth` | 0.8 |
| fuzzy (≥ 80% similar) | `nevisweath` | 0.7 × similarity (≈ 0.67) |

Weighted by field (name, email 1.0; description 0.7) and
averaged over the query terms. The whole query is also tried with separators
removed, so `NevisWealth`, `nevis wealth` and `neviswealth.com` all hit the
email domain with score 1.0. Matches below 0.25 are dropped.

Candidates are pre-selected in Postgres with `pg_trgm` trigram indexes (word
similarity ≥ 0.3, or a substring of a field with separators removed), so the
ranking above only runs on plausible clients, not the whole table.

#### How documents are matched

Hybrid search over Postgres, combining three signals:

| Signal | How | Catches |
|---|---|---|
| `semantic` | Each document is split into ~1000-character chunks (whole sentences, one sentence of overlap, title prepended), embedded with **`BAAI/bge-small-en-v1.5`** (384 dimensions) and stored in **pgvector** with an HNSW index. The query is embedded with BGE's retrieval instruction; a document's similarity is that of its best chunk. | Same meaning, different words: `stock market gains` → a fund performance report |
| `keyword` | Postgres full-text search (`english` stemming) on title (weight A) and content (weight B); any query word may match. | Exact terms the model blurs: names, `CH93…` account numbers, `Q1` |
| `synonyms` | The query is expanded with a **domain thesaurus** ([`src/services/search/synonyms.py`](../src/services/search/synonyms.py)); expanded phrases are matched as exact phrases with full-text search. | Domain equivalences: `address proof` → `utility bill`, `bank statement`, `lease agreement`… |

Each signal is mapped to `[0, 1]`:

- semantic: cosine similarity rescaled linearly from `[0.55, 0.80]`
  (calibrated for bge-small: unrelated text scores up to ~0.55);
- keyword and synonyms: full-text rank `r` as `r / (r + 0.2)`.

They are combined with a noisy-OR, so one strong signal is enough and agreeing
signals reinforce each other; synonyms count at 0.7× so literal matches rank
first:

```
score = 1 − (1 − semantic) · (1 − keyword) · (1 − 0.7 · synonyms)
```

Documents scoring below 0.15 are dropped, so unrelated queries
(`cryptocurrency`, `weather forecast`) return an empty list instead of the
"least dissimilar" documents.

**Why a thesaurus as well as embeddings?** We measured it: for `address proof`,
no tested embedding model (bge small/base/large, mxbai-large, nomic, gte-large,
arctic) nor cross-encoder reranker (bge-reranker-base, jina-reranker-v2) put a
utility bill above a passport or a lunch menu. Models capture topical
similarity, not KYC knowledge that a utility bill *is* a proof of address. That
knowledge is written down explicitly; extend the concept groups as new
document types appear.

#### Examples

```bash
curl 'localhost:8000/search?q=NevisWealth'                  # → John Doe (email)
curl 'localhost:8000/search?q=address%20proof&type=document' # → utility bill, bank statement
curl 'localhost:8000/search?q=Jon'                           # → John Doe (typo tolerant)
curl 'localhost:8000/search?q=stock%20market%20gains'         # → risk questionnaire (bonds, equities): meaning only
curl 'localhost:8000/search?q=passport&client_id=<id>'       # → that client's documents
```
