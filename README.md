## `client-doc-search`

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

### Development

**Required:** [`just`](https://just.systems), [`poetry`](https://python-poetry.org),
Python 3.12+, and [`docker`](https://www.docker.com) (for Postgres).

```bash
just install   # poetry install
just db        # start Postgres + pgvector on localhost:5433
just migrate   # apply database migrations (the app also does this on startup)
just run-dev   # dev server on :8000 with demo data (starts the db first)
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
cached; the Docker image bakes it in at build time. **Behind a TLS-intercepting
proxy** (e.g. Cloudflare Gateway), Python may reject the proxy's certificate:
point `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` at a CA bundle that includes it
for local runs, and pass it to the image build with
`CA_BUNDLE=/path/to/ca.pem just build`. On macOS a bundle can be exported from
the keychain:

```bash
security find-certificate -a -p /System/Library/Keychains/SystemRootCertificates.keychain \
  /Library/Keychains/System.keychain > ~/ca-bundle.pem
```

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

**Why Postgres + pgvector** (rather than a dedicated vector database such as
Qdrant, or OpenSearch): one database holds clients, documents, vectors and the
full-text and trigram indexes, so a document and its vectors are written in one
transaction and hybrid search is a single SQL query. pgvector's HNSW index
is comfortably fast at this project's scale; a dedicated vector database
becomes worthwhile for very large vector volumes, and can be introduced behind
`StorageService`.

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

#### Limitations and next steps

- **Embedding happens inside `POST /clients/{id}/documents`.** Fine for typical
  documents (milliseconds per chunk); very large documents (the limit is 1M
  characters ≈ 1000 chunks) take seconds. Move to a background job (returning
  `202 Accepted`) if uploads grow.
- **Changing the embedding model requires re-embedding.** The service refuses
  to start if the model's dimension doesn't match the stored vectors; a
  re-index command would be the next step. The semantic score calibration in
  `search/service.py` is specific to bge-small.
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
