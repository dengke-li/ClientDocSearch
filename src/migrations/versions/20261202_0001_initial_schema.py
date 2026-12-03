"""Initial schema: clients, documents and document chunks with embeddings.

Revision ID: 0001
Revises:
Create Date: 2026-12-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import context, op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Snapshot of src.services.storage.tables.DOCUMENT_SEARCH_VECTOR at this revision.
SEARCH_VECTOR = (
    "setweight(to_tsvector('english'::regconfig, title), 'A'::\"char\") || "
    "setweight(to_tsvector('english'::regconfig, content), 'B'::\"char\")"
)


def upgrade() -> None:
    # Set by the app (or env.py) from the configured embedding model.
    dimension = context.config.attributes["embedding_dimension"]

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.create_table(
        "clients",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("first_name", sa.Text(), nullable=False),
        sa.Column("last_name", sa.Text(), nullable=False),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "social_links",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column("search_compact", sa.Text(), nullable=False),
    )
    op.create_index(
        "clients_email_key", "clients", [sa.text("lower(email)")], unique=True
    )
    op.create_index(
        "clients_search_text_trgm",
        "clients",
        ["search_text"],
        postgresql_using="gin",
        postgresql_ops={"search_text": "gin_trgm_ops"},
    )
    op.create_index(
        "clients_search_compact_trgm",
        "clients",
        ["search_compact"],
        postgresql_using="gin",
        postgresql_ops={"search_compact": "gin_trgm_ops"},
    )

    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "client_id",
            sa.Uuid(),
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        # Full-Text Search (tsvector): Searching for specific words or phrases inside large blocks of text.
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(SEARCH_VECTOR, persisted=True),
            nullable=False,
        ),
    )
    op.create_index("documents_client_id", "documents", ["client_id", "created_at"])
    op.create_index(
        "documents_search_vector",
        "documents",
        ["search_vector"],
        postgresql_using="gin",
    )

    op.create_table(
        "document_chunks",
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("client_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), primary_key=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(dimension), nullable=False),
    )
    op.create_index(
        "document_chunks_embedding",
        "document_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index("document_chunks_client_id", "document_chunks", ["client_id"])


def downgrade() -> None:
    op.drop_table("document_chunks")
    op.drop_table("documents")
    op.drop_table("clients")
    # The extensions are left installed: other database objects may use them.
