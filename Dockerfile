# syntax=docker/dockerfile:1.4
FROM python:3.12-slim

WORKDIR /client-doc-search

RUN pip install --no-cache-dir poetry==2.5.2 \
    && poetry config virtualenvs.create false

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root --no-interaction

# Bake the embedding model into the image so containers start offline.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV CLIENT_DOC_SEARCH_EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    CLIENT_DOC_SEARCH_EMBEDDING_CACHE_DIR=/models \
    HF_HUB_OFFLINE=0
# Behind a TLS-intercepting proxy, pass its CA bundle as a build secret:
#   docker build --secret id=ca_bundle,src=/path/to/ca.pem ...
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -f /run/secrets/ca_bundle ]; then \
        export SSL_CERT_FILE=/run/secrets/ca_bundle \
               REQUESTS_CA_BUNDLE=/run/secrets/ca_bundle; \
    fi \
    && python -c "from fastembed import TextEmbedding; \
TextEmbedding('${EMBEDDING_MODEL}', cache_dir='/models')"
# Never reach out to Hugging Face at runtime.
ENV HF_HUB_OFFLINE=1

COPY src ./src

ARG TAG=dev
ENV CLIENT_DOC_SEARCH_VERSION=${TAG}
ENV PYTHONPATH="/client-doc-search"

EXPOSE 8000
CMD ["fastapi", "run", "src/api/app.py", "--host", "0.0.0.0", "--port", "8000"]
