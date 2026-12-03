"""
Keeps the database schema up to date by running the Alembic migrations in
`src/migrations` (the migration scripts and Alembic's `env.py`) from
application code: the app calls `upgrade()` on startup. The `alembic` command
line (`just migrate`) runs the same scripts via `alembic.ini`.

`engine_url` and `compare_type` are also used by `src/migrations/env.py`, so the
app and the command line connect and compare schemas the same way.
"""

from pathlib import Path

from alembic import command
from alembic.config import Config
from pgvector.sqlalchemy import Vector
from sqlalchemy import Engine, func, select
from sqlalchemy.engine import make_url

MIGRATIONS = Path(__file__).parents[2] / "migrations"  # src/migrations
# Arbitrary key for the Postgres advisory lock that serialises migrations.
MIGRATION_LOCK = 73195


def engine_url(database_url: str) -> str:
    """
    `database_url` with the psycopg (v3) driver, which SQLAlchemy only uses
    when named; a plain `postgresql://` URL would otherwise mean psycopg2.
    """
    url = make_url(database_url)
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+psycopg")
    return url.render_as_string(hide_password=False)


def compare_type(context, inspected_column, metadata_column, inspected, metadata):
    """
    Autogenerate type comparison. The vector dimension is set by the migration
    from the configured model, not by the ORM model (see ChunkRow.embedding),
    so it is not reported as a change.
    """
    if isinstance(metadata, Vector):
        return False
    return None  # Alembic's default comparison.


def config(**attributes) -> Config:
    alembic = Config()
    alembic.set_main_option("script_location", str(MIGRATIONS))
    alembic.attributes.update(attributes)
    return alembic


def upgrade(engine: Engine, embedding_dimension: int, revision: str = "head") -> None:
    """Migrates the database to `revision`; safe to run from several processes."""
    with engine.begin() as connection:
        connection.execute(select(func.pg_advisory_xact_lock(MIGRATION_LOCK)))
        command.upgrade(
            config(connection=connection, embedding_dimension=embedding_dimension),
            revision,
        )


def downgrade(engine: Engine, revision: str) -> None:
    with engine.begin() as connection:
        connection.execute(select(func.pg_advisory_xact_lock(MIGRATION_LOCK)))
        command.downgrade(config(connection=connection), revision)
