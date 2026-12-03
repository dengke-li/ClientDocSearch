import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect

from src.services.storage import schema
from src.services.storage.service import PostgresStorageService
from src.services.storage.tables import Base
from tests.conftest import TEST_DATABASE_URL
from tests.fakes import DIMENSION


def test_models_match_migrations(postgres):
    """Fails when tables.py changed without a migration (`just migration`)."""
    with postgres.engine.connect() as conn:
        context = MigrationContext.configure(
            conn, opts={"compare_type": schema.compare_type}
        )
        assert compare_metadata(context, Base.metadata) == []


def test_downgrade_and_upgrade_round_trip(postgres):
    schema.downgrade(postgres.engine, "base")
    tables = set(inspect(postgres.engine).get_table_names())
    assert tables == {"alembic_version"}

    schema.upgrade(postgres.engine, embedding_dimension=DIMENSION)
    tables = set(inspect(postgres.engine).get_table_names())
    assert tables >= {"clients", "documents", "document_chunks"}


def test_upgrade_is_idempotent(postgres):
    schema.upgrade(postgres.engine, embedding_dimension=DIMENSION)


def test_mismatched_embedding_dimension_is_refused(postgres):
    other = PostgresStorageService(TEST_DATABASE_URL, dimension=DIMENSION + 1)
    try:
        with pytest.raises(RuntimeError, match="Re-index"):
            other.initialize()
    finally:
        other.close()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h:5432/db", "postgresql+psycopg://u:p@h:5432/db"),
        ("postgresql+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
    ],
)
def test_engine_url_uses_psycopg3(url, expected):
    assert schema.engine_url(url) == expected
