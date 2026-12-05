# Architecture

The service's components and how requests move through them. The source
layout and the design decisions are in the
[README](../README.md#architecture); the API itself is in [`API.md`](API.md).

In the diagrams, blue dashed boxes run inside Postgres, and orange dashed
boxes involve the optional LLM.

## Components

```mermaid
flowchart TB
    http["HTTP client"] -->|JSON| api

    subgraph api["FastAPI · src/api"]
        direction LR
        r_docs["POST, GET /clients/{id}/documents<br/>GET /documents/{id}<br/>GET /documents/{id}/summary"]
        r_search["GET /search"]
        r_clients["POST, GET /clients<br/>GET /clients/{id}"]
    end

    r_docs --> docsvc
    r_search --> searchsvc
    r_clients --> clientsvc

    docsvc["<b>DocumentService</b><br/>create: chunk → embed → store<br/>summarize: stored, else LLM"]
    searchsvc["<b>SearchService</b><br/>clients: trigram candidates → rank<br/>documents: hybrid → noisy-OR"]
    clientsvc["<b>ClientService</b><br/>create · get · list<br/>same email → 409"]

    embedder["<b>Embedder</b><br/>bge-small-en-v1.5<br/>ONNX, in-process"]
    llm["<b>LLM client</b> (optional)<br/>not configured → 503"]
    endpoint["LLM endpoint<br/>OpenAI-compatible"]

    docsvc -->|summarize| llm
    llm -.->|HTTPS| endpoint
    docsvc -->|chunks| embedder
    searchsvc -->|query| embedder

    subgraph pg["Postgres 17 · pgvector · pg_trgm, via StorageService"]
        direction LR
        t_summaries["document_summaries<br/>key: document, model"]
        t_documents["documents<br/>tsvector · GIN"]
        t_chunks["document_chunks<br/>vector(384) · HNSW"]
        t_clients["clients<br/>trigram GIN"]
    end

    docsvc -->|reads, writes| pg
    searchsvc -->|2 search queries| pg
    clientsvc -->|rows| pg

    classDef postgres stroke:#2f6496,stroke-width:2px,stroke-dasharray:6 4
    classDef external stroke:#c08a1e,stroke-width:2px,stroke-dasharray:6 4
    class pg postgres
    class llm,endpoint external
```

Routes stay thin and call one service each. Every service reaches Postgres
through the `StorageService` interface, which tests can replace. Document
content leaves the process only on the dashed path to the LLM endpoint, when a
summary is requested and an endpoint is configured.

## One search request

`GET /search` runs two independent lanes and merges them. Both produce scores
between 0 and 1, so clients and documents rank together.

```mermaid
flowchart LR
    q["GET /search?q=…"] --> c1
    q --> d1

    subgraph clients["Clients"]
        direction LR
        c1["<b>Normalize</b><br/>words, minus stopwords<br/>+ whole query squashed<br/>NevisWealth → neviswealth"]
        c2["<b>Trigram candidates</b><br/>word_similarity ≥ 0.3<br/>or squashed text LIKE match<br/>best 200 · GIN index"]
        c3["<b>Rank in Python</b><br/>exact 1.0 · prefix 0.9<br/>substring 0.8 · typo ≤ 0.7<br/>keep ≥ 0.25"]
        c1 -->|query| c2 -->|"≤ 200"| c3
    end

    subgraph documents["Documents"]
        direction LR
        d1["<b>Prepare query</b><br/>stemmed terms<br/>+ synonym phrases<br/>+ query vector"]
        d2["<b>Hybrid candidates</b>, 1 query<br/>nearest chunks (HNSW)<br/>∪ full-text: words, phrases<br/>+ best chunk per document"]
        d3["<b>Noisy-OR score</b><br/>1 − (1−sem)(1−kw)(1−0.7·syn)<br/>keep ≥ 0.15"]
        d1 -->|params| d2 -->|signals| d3
    end

    c3 --> merge["<b>Merge</b><br/>sort by score<br/>cut to limit"]
    d3 --> merge

    classDef postgres stroke:#2f6496,stroke-width:2px,stroke-dasharray:6 4
    class c2,d2 postgres
```

Each lane runs one broad, index-backed query in Postgres, then scores the
results precisely. The minimum scores are what make an unrelated query such as
`weather forecast` return nothing, since vector search always returns its
nearest neighbours.

## Adding a document

```mermaid
flowchart LR
    a1["POST /clients/{id}/documents<br/>unknown client → 404"] -->|text| a2
    a2["<b>Chunk</b><br/>1000 chars, 20% overlap<br/>semantic-text-splitter"] -->|chunks| a3
    a3["<b>Embed chunks</b><br/>local model, one batch"] -->|vectors| a4
    a4["<b>Insert in one transaction</b><br/>documents row (tsvector computed)<br/>document_chunks rows"]

    classDef postgres stroke:#2f6496,stroke-width:2px,stroke-dasharray:6 4
    class a4 postgres
```

Embedding happens once, when the document is written. The only slow work on a
write is chunking and local embedding.

## Summarizing a document

```mermaid
flowchart LR
    s1["GET /documents/{id}/summary<br/>unknown document → 404"] --> s2{"LLM<br/>configured?"}
    s2 -->|no| e503["503 Service Unavailable"]
    s2 -->|yes| s3{"Summary stored for<br/>this document and model?"}
    s3 -->|yes| ret["Return it"]
    s3 -->|no| s4["<b>Map-reduce with the LLM</b><br/>parts ≤ 24,000 chars, 4 calls in parallel<br/>part summaries combined, ≤ 1,500 chars"]
    s4 --> save["Save to document_summaries<br/>and return it"]

    classDef postgres stroke:#2f6496,stroke-width:2px,stroke-dasharray:6 4
    classDef external stroke:#c08a1e,stroke-width:2px,stroke-dasharray:6 4
    class s3,save postgres
    class s4 external
```

A summary is generated on the first request and stored, so later requests for
the same document and model never call the LLM again. Both early exits (not
configured, already stored) happen before any document text is sent out.
