## `client-doc-search`

[![CI](https://github.com/dengke-li/ClientDocSearch/actions/workflows/ci.yml/badge.svg)](https://github.com/dengke-li/ClientDocSearch/actions/workflows/ci.yml)

A FastAPI service to store clients and their documents, and search across
both:

1. **Clients** by name, email or description — `NevisWealth` finds the client
   with email `john.doe@neviswealth.com`.
2. **Documents** by content and meaning — `address proof` also finds documents
   containing `utility bill`; `stock market gains` finds a fund performance
   report.
3. **Summaries** of document content, written by an LLM
   (any OpenAI-compatible endpoint) via `GET /documents/{id}/summary`.

Document search is hybrid: embeddings from a Hugging Face model
(`BAAI/bge-small-en-v1.5`) stored in Postgres with **pgvector**, Postgres
full-text search, and a domain thesaurus for equivalences that embedding
models don't know (see [`docs/API.md`](docs/API.md#how-documents-are-matched)).

---

### API

| Method | Path | Description |
|---|---|---|
| `POST` | `/clients` | Create a client |
| `GET` | `/clients` | List clients |
| `GET` | `/clients/{id}` | Get a client |
| `POST` | `/clients/{id}/documents` | Create a document for a client |
| `GET` | `/clients/{id}/documents` | List a client's documents |
| `GET` | `/documents/{id}` | Get a document |
| `GET` | `/documents/{id}/summary` | LLM summary of a document (`503` if no LLM is configured) |
| `GET` | `/search?q=…` | Search clients and documents |
| `GET` | `/health` | Health check |

Full reference, status codes and the ranking model:
[`docs/API.md`](docs/API.md). Once running, Swagger UI is at
[`/docs`](http://localhost:8000/docs) and ReDoc at
[`/redoc`](http://localhost:8000/redoc).

---

### Examples

Real requests and responses, captured on an empty database with
`just run-dev false` (the dev server without demo data). The commands use
[`jq`](https://jqlang.org) to keep the created IDs for the next steps.

With the demo data loaded (`just run-dev`), John and Maria already exist:
creating them returns `409`, so take their IDs from the list instead, and
expect the demo documents in search results too (scores will differ):

```bash
JOHN=$(curl -s localhost:8000/clients | jq -r '.[] | select(.email=="john.doe@neviswealth.com") | .id')
MARIA=$(curl -s localhost:8000/clients | jq -r '.[] | select(.email=="maria.garcia@alpinecapital.ch") | .id')
```

#### Create clients

```bash
JOHN=$(curl -s -X POST localhost:8000/clients \
  -H 'Content-Type: application/json' \
  -d '{
    "first_name": "John",
    "last_name": "Doe",
    "email": "john.doe@neviswealth.com",
    "description": "Entrepreneur relocating to Geneva.",
    "social_links": ["https://www.linkedin.com/in/johndoe"]
  }' | jq -r .id)

MARIA=$(curl -s -X POST localhost:8000/clients \
  -H 'Content-Type: application/json' \
  -d '{
    "first_name": "Maria",
    "last_name": "Garcia",
    "email": "maria.garcia@alpinecapital.ch",
    "description": "Retired surgeon with a conservative risk profile."
  }' | jq -r .id)
```

`201 Created`, with a `Location: /clients/{id}` header and the client:

```json
{
  "id": "0d117011-c78d-40e0-83ed-2a7732f8194e",
  "first_name": "John",
  "last_name": "Doe",
  "email": "john.doe@neviswealth.com",
  "description": "Entrepreneur relocating to Geneva.",
  "social_links": ["https://www.linkedin.com/in/johndoe"]
}
```

Emails are unique, ignoring case: creating another client with
`John.Doe@NevisWealth.com` returns `409 Conflict`:

```json
{ "detail": "A client with email John.Doe@neviswealth.com already exists." }
```

#### Create documents

```bash
curl -s -X POST localhost:8000/clients/$JOHN/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "title": "Utility bill - March 2024",
    "content": "Electricity bill from SIG for 12 Rue du Lac, 1207 Geneva. Customer: John Doe. Billing period: March 2024. Amount due: CHF 84.20."
  }'

curl -s -X POST localhost:8000/clients/$MARIA/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "title": "Risk questionnaire",
    "content": "Investment profile of Maria Garcia. Investment horizon: 5 years. She prefers capital preservation and accepts only limited exposure to equity markets."
  }'

curl -s -X POST localhost:8000/clients/$MARIA/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "title": "Passport",
    "content": "Spanish passport of Maria Garcia, number PAB123456, valid until 2031."
  }'
```

`201 Created`, with a `Location: /documents/{id}` header and the document:

```json
{
  "id": "630eee2d-1973-46f0-8d49-4e2e8438e9ff",
  "client_id": "0d117011-c78d-40e0-83ed-2a7732f8194e",
  "title": "Utility bill - March 2024",
  "content": "Electricity bill from SIG for 12 Rue du Lac, 1207 Geneva. Customer: John Doe. Billing period: March 2024. Amount due: CHF 84.20.",
  "created_at": "2026-12-03T18:14:22.719607Z"
}
```

An unknown client returns `404 Not Found`:
`{ "detail": "Client does-not-exist not found." }`.

#### Search

**A client by email domain:** `NevisWealth` matches the `neviswealth` in
`john.doe@neviswealth.com`, ignoring case and the missing separator.

```bash
curl -s 'localhost:8000/search?q=NevisWealth'
```

```json
[
  {
    "type": "client",
    "score": 1.0,
    "matched_fields": ["email"],
    "client": {
      "id": "0d117011-c78d-40e0-83ed-2a7732f8194e",
      "first_name": "John",
      "last_name": "Doe",
      "email": "john.doe@neviswealth.com",
      "description": "Entrepreneur relocating to Geneva.",
      "social_links": ["https://www.linkedin.com/in/johndoe"]
    }
  }
]
```

A misspelling still matches, with a lower score: `q=Jon` returns John Doe
with `"score": 0.6` and `"matched_fields": ["name", "email"]`.

**A document by a related term:** `address proof` finds the utility bill,
although the bill contains neither word. The domain synonym list knows that
a utility bill is accepted as proof of address (`score_details.synonyms`).

```bash
curl -s 'localhost:8000/search?q=address%20proof'
```

```json
[
  {
    "type": "document",
    "score": 0.6125,
    "score_details": { "semantic": 0.0, "keyword": 0.0, "synonyms": 0.875 },
    "matched_terms": ["utility bill", "electricity bill"],
    "passage": "Electricity bill from SIG for 12 Rue du Lac, 1207 Geneva. Customer: John Doe. Billing period: March 2024. Amount due: CHF 84.20.",
    "document": {
      "id": "630eee2d-1973-46f0-8d49-4e2e8438e9ff",
      "client_id": "0d117011-c78d-40e0-83ed-2a7732f8194e",
      "title": "Utility bill - March 2024",
      "content": "Electricity bill from SIG for 12 Rue du Lac, 1207 Geneva. Customer: John Doe. Billing period: March 2024. Amount due: CHF 84.20.",
      "created_at": "2026-12-03T18:14:22.719607Z"
    }
  }
]
```

**A document by meaning:** `cautious investor` shares no word with the risk
questionnaire; the embedding model finds it because "prefers capital
preservation and accepts only limited exposure" means the same thing
(`score_details.semantic`).

```bash
curl -s 'localhost:8000/search?q=cautious%20investor'
```

```json
[
  {
    "type": "document",
    "score": 0.4184,
    "score_details": { "semantic": 0.4184, "keyword": 0.0, "synonyms": 0.0 },
    "matched_terms": [],
    "passage": "Investment profile of Maria Garcia. Investment horizon: 5 years. She prefers capital preservation and accepts only limited exposure to equity markets.",
    "document": {
      "id": "75d2f82d-026a-46a5-98af-7ce2eeb42004",
      "client_id": "eafeb3bb-bb27-48b8-a20f-eeb06ddcf9a5",
      "title": "Risk questionnaire",
      "content": "Investment profile of Maria Garcia. Investment horizon: 5 years. She prefers capital preservation and accepts only limited exposure to equity markets.",
      "created_at": "2026-12-03T18:14:04.308596Z"
    }
  }
]
```

**A document by exact keyword**, such as an identifier:

```bash
curl -s 'localhost:8000/search?q=PAB123456'
```

```json
[
  {
    "type": "document",
    "score": 0.6667,
    "score_details": { "semantic": 0.0, "keyword": 0.6667, "synonyms": 0.0 },
    "matched_terms": ["pab123456"],
    "passage": "Spanish passport of Maria Garcia, number PAB123456, valid until 2031.",
    "document": {
      "id": "df5a6a7e-69c1-44d0-a447-dae0e6fa4913",
      "client_id": "eafeb3bb-bb27-48b8-a20f-eeb06ddcf9a5",
      "title": "Passport",
      "content": "Spanish passport of Maria Garcia, number PAB123456, valid until 2031.",
      "created_at": "2026-12-03T18:14:04.333294Z"
    }
  }
]
```

**Filters:** `type` restricts the result kinds (repeatable), `client_id`
searches one client's documents, and `limit` caps the results (default 20).

```bash
curl -s "localhost:8000/search?q=passport&type=document&client_id=$MARIA"  # the passport
curl -s "localhost:8000/search?q=passport&type=document&client_id=$JOHN"   # []
```

**No match** returns `200` with an empty list (`q=weather forecast` → `[]`);
a blank query returns `422`.

#### Summarize a document

```bash
curl -s localhost:8000/documents/630eee2d-1973-46f0-8d49-4e2e8438e9ff/summary
```

With an LLM endpoint configured (see [Development](#development)), returns
`200` with the summary; the response shape is in
[`docs/API.md`](docs/API.md#get-documentsidsummary). Without one,
`503 Service Unavailable`:

```json
{
  "detail": "Document summaries are not available: no LLM endpoint is configured (set CLIENT_DOC_SEARCH_LLM_BASE_URL and CLIENT_DOC_SEARCH_LLM_MODEL)."
}
```

---

### Development

**Required:** [`just`](https://just.systems), [`poetry`](https://python-poetry.org),
Python 3.12+, and [`docker`](https://www.docker.com) (for Postgres).

```bash
just install   # poetry install
just db        # start Postgres + pgvector on localhost:5433
just migrate   # apply database migrations (the app also does this on startup)
just run-dev   # dev server on :8000 with demo data (`just run-dev false`: none)
just tests     # start the db and run pytest (uses a separate test database)
just check     # ruff lint + format check (just fix to auto-fix)
just run       # build the image and start the whole stack with docker compose
just teardown  # stop the stack (the Postgres volume is kept)
```

`just --list` shows every command.

**Document summaries** need an LLM endpoint; without one,
`GET /documents/{id}/summary` returns `503` and everything else works. Any
OpenAI-compatible API will do:

```bash
# Local dev server
CLIENT_DOC_SEARCH_LLM_BASE_URL=https://api.openai.com/v1 \
CLIENT_DOC_SEARCH_LLM_MODEL=gpt-4o-mini \
CLIENT_DOC_SEARCH_LLM_API_KEY=sk-... just run-dev

# Docker Compose (passed through as CLIENT_DOC_SEARCH_LLM_*)
LLM_BASE_URL=https://api.openai.com/v1 LLM_MODEL=gpt-4o-mini LLM_API_KEY=sk-... just run

# A local model with Ollama (no key; from inside Docker use host.docker.internal)
CLIENT_DOC_SEARCH_LLM_BASE_URL=http://localhost:11434/v1 \
CLIENT_DOC_SEARCH_LLM_MODEL=llama3.1 just run-dev
```

The embedding model (~70 MB) is downloaded from Hugging Face on first use and
cached; the Docker image bakes it in at build time.

Configuration is read from environment variables:

| Variable | Default | Description |
|---|---|---|
| `CLIENT_DOC_SEARCH_DATABASE_URL` | `postgresql://postgres:postgres@localhost:5433/client_doc_search` | Postgres with pgvector |
| `CLIENT_DOC_SEARCH_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Hugging Face model (fastembed-supported) |
| `CLIENT_DOC_SEARCH_EMBEDDING_DIMENSION` | `384` | Must match the model |
| `CLIENT_DOC_SEARCH_EMBEDDING_CACHE_DIR` | fastembed default | Model cache directory |
| `CLIENT_DOC_SEARCH_LLM_BASE_URL` | unset | OpenAI-compatible API for summaries, e.g. `https://api.openai.com/v1` |
| `CLIENT_DOC_SEARCH_LLM_MODEL` | unset | e.g. `gpt-4o-mini`; summaries need this and the URL |
| `CLIENT_DOC_SEARCH_LLM_API_KEY` | unset | Bearer token, if the endpoint needs one |
| `CLIENT_DOC_SEARCH_LLM_TIMEOUT` | `60` | Seconds per LLM call |
| `CLIENT_DOC_SEARCH_SEED_DATA` | `false` (`true` in compose) | Load demo clients and documents on startup |
| `CLIENT_DOC_SEARCH_DEBUG` | `false` | Debug logging |
| `CLIENT_DOC_SEARCH_TEST_DATABASE_URL` | `…/client_doc_search_test` | Database the tests use (created automatically) |

---

### Architecture

Diagrams of the components, a search request, and the document write and
summary paths: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```
src/
  api/            HTTP layer: routes + request/response models per resource,
                  dependency wiring, domain-error → HTTP-status mapping
  models/         Domain models (Client, Document, search matches, errors)
  services/       Business logic, one folder per feature (mirrors api/)
    clients/
      service.py      ClientService - create/get/list, unique emails
    documents/
      service.py      DocumentService - create (chunk + embed + store)/get/list,
                      summarize (generated once, then stored)
      chunking.py     Overlapping chunks for embedding (semantic-text-splitter)
      summary.py      LLM summarizer (splits and combines long documents)
    search/
      service.py      SearchService - client ranking + hybrid document scoring
      synonyms.py     Domain thesaurus for query expansion
      text.py         Tokenization, stemming, normalisation
    storage/
      service.py      StorageService interface + Postgres implementation
                      (SQLAlchemy ORM for reads/writes, SQL for hybrid retrieval)
      tables.py       SQLAlchemy table models and indexes (pgvector HNSW,
                      full-text GIN, trigram GIN)
      schema.py       Runs the Alembic migrations (src/migrations) from the app
    ai/
      embedding.py    Embedder interface + Hugging Face model via fastembed (ONNX)
      llm.py          LLMClient interface + OpenAI-compatible HTTP client
  migrations/     Alembic environment and versioned schema migrations
  common/         Settings, logging, demo seed data
tests/
  services/       Core logic, storage and migrations (fake embedder, real Postgres)
  integration/    Search quality with the real embedding model
  api/            HTTP contract: status codes, validation, response shapes
```

Routes only translate HTTP ↔ service calls; services raise domain errors
(`NotFoundError` → `404`, `ConflictError` → `409`) that `src/api/errors.py`
maps to responses. Services depend on the `StorageService` and `Embedder`
interfaces, which FastAPI injects (`src/api/dependencies.py`); tests swap in a
test database and a deterministic fake embedder.

**Database access.** Tables are SQLAlchemy models (`storage/tables.py`); plain reads
and writes go through the ORM, while the two search queries (trigram client
candidates, hybrid document retrieval) stay as SQL, since they rely on
Postgres-specific operators, CTEs and a `LATERAL` join that read better as SQL.
The ORM models are persistence models only: storage maps them to the domain
models in `src/models`, so services never see them.

**Schema migrations** are managed by [Alembic](https://alembic.sqlalchemy.org)
(`src/migrations/versions/`). The app migrates to the latest revision on
startup (under an advisory lock, so concurrent instances are safe);
`just migrate` does the same from the command line. To change the schema,
edit `storage/tables.py`, run `just migration "describe the change"`, and review the
generated file. A test fails if the models and the migrations disagree. The
vector column's size comes from `CLIENT_DOC_SEARCH_EMBEDDING_DIMENSION` when
the first migration runs.

#### Design decisions and trade-offs

| Decision | Alternative | Why | Cost |
|---|---|---|---|
| One `GET /search` for clients and documents, results tagged with `type` | Separate `/clients/search`, `/documents/search` | Matches the given spec (one query, one array); `type` and `client_id` narrow it | Clients must branch on `type` |
| Hybrid document search: embeddings + full-text + synonym list | Embeddings only | 7 embedding models and 2 rerankers were measured: none ranks a utility bill as "address proof". Embeddings add meaning (`cautious investor`), full-text adds exact identifiers (`PAB123456`) | Three signals to tune; the synonym list needs maintaining |
| Synonym list in code (`search/synonyms.py`) | Fine-tune an embedding model on wealth-management pairs | Precise, auditable, testable, no training data needed | Only knows the phrases listed |
| Postgres + pgvector for everything | Qdrant / OpenSearch beside a database | One store: a document and its vectors are written in one transaction, hybrid retrieval is one query | A dedicated engine scales further; it can be added behind `StorageService` |
| `bge-small-en-v1.5` on ONNX (fastembed) | Larger models, PyTorch | Small (384 dimensions), fast on CPU, 1 GB image; larger models did no better on the key example | English only; score thresholds are calibrated for this model |
| Client ranking in Python over trigram candidates | All in SQL | Explicit tiers (exact > prefix > substring > typo) and `matched_fields` are easy to test and explain | Two steps; candidates are capped at 200 |
| Fixed, hand-calibrated scoring (noisy-OR of three signals) | Learned ranking | Transparent, deterministic, no labelled data | Constants to re-tune when the model or data change |
| Embed synchronously during upload | Background job process pending request (`202 Accepted`) | Simple; a document is searchable as soon as `201` returns | Very large uploads can occupy most cpu cores and make searches slower |
| LLM summaries on request, stored once | Extractive summary; summarize at upload | Readable summaries; uploads don't depend on the LLM; one LLM call per document | Needs an approved LLM endpoint (`503` without one); first request is slow |
| SQLAlchemy ORM for CRUD, SQL text for the two search queries | All ORM, or all SQL | Short CRUD code and Alembic migrations, while the search SQL stays readable | Two styles of database code |

#### Limitations and next steps

- **Embedding happens inside `POST /clients/{id}/documents`.** Fine for typical
  documents (milliseconds per chunk); very large documents (the limit is 1M
  characters ≈ 1000 chunks) take seconds. Move to a background job (returning
  `202 Accepted`) if uploads grow.
- **Changing the embedding model requires re-embedding.** The service refuses
  to start if the model's dimension doesn't match the stored vectors; a
  re-index command would be the next step. The semantic score calibration in
  `search/service.py` is specific to bge-small.
- **`matched_terms` can miss a keyword match.** It is computed in Python with
  a light plural-only stemmer, while Postgres full-text uses the full English
  stemmer: a document containing "addressed" gets a `keyword` score for the
  query `address`, but `address` is not listed. Computing it in SQL
  (`ts_headline`) would make them agree.
- **English only.** For French/German documents switch to a multilingual
  model (e.g. `intfloat/multilingual-e5-small`), the full-text configuration
  and the thesaurus.
- **Summaries send document content to the configured LLM endpoint.** These
  are client documents (identity papers, bank statements): use an endpoint
  approved for such data — e.g. an EU-hosted Azure OpenAI deployment or a
  self-hosted model (vLLM, Ollama) — not a public API by default. The app logs
  the endpoint's host at startup, and `/health` reports whether summaries are
  enabled.
- **The first summary request waits for the LLM.** For very long documents
  (many parts) this can take tens of seconds; generating summaries in a
  background job after upload would hide that.
