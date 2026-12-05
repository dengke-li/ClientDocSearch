# AGENTS.md

Instructions for AI agents working in this repository.

## Project Overview

`client-doc-search` is a Python FastAPI service storing clients and their
documents, with a search API across both. Data lives in Postgres with pgvector
(behind the `StorageService` interface); document search is hybrid (Hugging Face
embeddings + full-text + a domain thesaurus). See `README.md` for architecture and `docs/API.md`
for the API.

## Tech Stack

- **Language**: Python 3.12+ (managed with [Poetry](https://python-poetry.org/))
- **Framework**: FastAPI, Pydantic
- **Linting / Formatting**: [Ruff](https://docs.astral.sh/ruff/)
- **Testing**: pytest
- **Storage / search**: Postgres 17 + pgvector, pg_trgm, full-text search
- **Database access**: SQLAlchemy 2 (psycopg 3 driver), Alembic migrations
- **Embeddings**: `BAAI/bge-small-en-v1.5` via fastembed (ONNX); chunking with
  `semantic-text-splitter`
- **Summaries**: an LLM behind any OpenAI-compatible endpoint (httpx); optional
- **Infrastructure**: Docker, Docker Compose
- **Task runner**: [just](https://just.systems/)

## Common Commands

| Command | Description |
|---|---|
| `just install` | Install dependencies |
| `just check` | Lint and format checks (non-destructive) |
| `just fix` | Auto-fix lint and format issues |
| `just db` | Start Postgres (pgvector) on port 5433 |
| `just migrate` | Apply migrations (the app also migrates on startup) |
| `just migration "msg"` | Autogenerate a migration from `src/services/storage/tables.py` |
| `just run-dev` | Dev server with demo data on port 8000 (`just run-dev false`: none) |
| `just tests` | Start Postgres and run the tests (`just tests -k search` to filter) |
| `just openapi` | Regenerate `docs/openapi.json` |
| `just run` / `just teardown` | Start / stop via Docker Compose |
| `just build` | Build the Docker image (default `linux/arm64`, tag `dev`) |

## Conventions

- Services are grouped by feature in `src/services/<feature>/` (clients,
  documents, search) plus `storage/` and `ai/` (embedding model, LLM).
- Routes stay thin: validate input, call a service, map to an output model.
- Services raise domain errors from `src/models/errors.py`; never
  `HTTPException` outside `src/api`.
- New search synonyms go in `src/services/search/synonyms.py`, with a test.
- Schema changes: edit `src/services/storage/tables.py`, then `just migration "…"` and
  review the generated file in `src/migrations/versions/`. Never edit a
  migration that has been applied elsewhere; add a new one.
- Storage uses the ORM for plain reads/writes and `text()` SQL for search
  queries. ORM rows stay inside `storage/service.py`; services get domain models.
- Search-quality tests with the real model live in `tests/integration/`.
- Tests never call a real LLM: use `FakeLLM` (`tests/fakes.py`); the `llm`
  fixture can be overridden with `None` to test "not configured" (`503`).
- Never return or log full LLM request/response bodies: they contain client
  document content.
- Before committing: `just fix && just check && just tests`, and
  `just openapi` if the API changed. CI (`.github/workflows/ci.yml`) runs the
  same checks on every pull request, fails if `docs/openapi.json` is stale,
  and builds the Docker image.
