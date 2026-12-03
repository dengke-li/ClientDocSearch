"""
Alembic environment, used both by the CLI (`just migrate`) and by the app on
startup (`src.services.storage.schema.upgrade`).

The app passes an open connection and the embedding dimension through
`config.attributes`; the CLI falls back to the app settings for both.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine

from src.common.settings import Settings
from src.services.storage.schema import compare_type, engine_url
from src.services.storage.tables import Base

config = context.config
if config.config_file_name is not None and not config.attributes.get("connection"):
    # CLI only: the app keeps its own logging configuration.
    fileConfig(config.config_file_name)

settings = Settings()
config.attributes.setdefault("embedding_dimension", settings.embedding_dimension)


def run(connection) -> None:
    context.configure(
        connection=connection, target_metadata=Base.metadata, compare_type=compare_type
    )
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("Offline (--sql) migrations are not supported.")

if (connection := config.attributes.get("connection")) is not None:
    run(connection)
else:
    engine = create_engine(engine_url(settings.database_url))
    with engine.begin() as connection:
        run(connection)
    engine.dispose()
