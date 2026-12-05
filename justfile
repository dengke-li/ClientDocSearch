set quiet

# Optional CA bundle for TLS-intercepting proxies (used when downloading the
# embedding model during `just build`), e.g. CA_BUNDLE=~/ca.pem just build.
ca_bundle := env("CA_BUNDLE", "")

[doc("Installs dependencies (including dev tools).")]
install:
    poetry install

[doc("Checks (via ruff) Python linting.")]
check-lint:
    poetry run ruff check

[doc("Fixes (via ruff) Python linting.")]
fix-lint:
    poetry run ruff check --fix

[doc("Checks (via ruff) Python formatting.")]
check-format:
    poetry run ruff format --check

[doc("Fixes (via ruff) Python formatting.")]
fix-format:
    poetry run ruff format

[doc("Checks (via ruff) Python linting and formatting.")]
check: check-lint check-format

[doc("Fixes (via ruff) Python linting and formatting.")]
fix: fix-lint fix-format

[doc("Starts only Postgres (pgvector) with docker compose, on port 5433.")]
db:
    docker compose up --wait postgres

[doc("Migrates the database to the latest schema (the app also does this on startup).")]
migrate: db
    poetry run alembic upgrade head

[doc("Creates a migration from changes to src/services/storage/tables.py; review it before committing.")]
migration MESSAGE: migrate
    poetry run alembic revision --autogenerate -m "{{MESSAGE}}"

[doc("Runs the development server against `just db`, with demo data (`just run-dev false` for none).")]
run-dev SEED="true": db
    # PYTHONPATH: `src` has no __init__.py, so fastapi would only put src/api
    # on the import path and `import src...` would fail (same as the Dockerfile).
    PYTHONPATH=. CLIENT_DOC_SEARCH_SEED_DATA={{SEED}} poetry run fastapi dev src/api/app.py

[doc("Runs the whole stack with docker compose (builds the image if needed).")]
run *OPTIONS: build
    docker compose up --wait {{OPTIONS}}

[doc("Tears down the stack with docker compose (data volume is kept).")]
teardown:
    docker compose down

[doc("Runs the tests against `just db`. Extra arguments are passed to pytest.")]
run-tests *ARGS:
    poetry run pytest --verbose {{ARGS}}

[doc("Starts Postgres, runs the tests, and leaves Postgres running.")]
tests *ARGS: db (run-tests ARGS)

[doc("Exports the OpenAPI spec to docs/openapi.json.")]
openapi:
    mkdir -p docs
    poetry run python -c "import json; from src.api.app import app; print(json.dumps(app.openapi(), indent=2))" > docs/openapi.json

[doc("Builds the services's docker image.")]
build PLATFORM="linux/arm64" TAG="dev":
    docker build \
        --build-arg TAG={{TAG}} \
        --platform {{PLATFORM}} \
        {{ if ca_bundle != "" { "--secret id=ca_bundle,src=" + ca_bundle } else { "" } }} \
        --tag client-doc-search:{{TAG}} \
        .
