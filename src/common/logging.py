import logging

from src.common.settings import Settings


def setup_logger(settings: Settings) -> None:
    """Configures the root logger with a single console handler."""
    level = logging.DEBUG if settings.debug else logging.INFO

    logger = logging.getLogger()
    logger.setLevel(level)
    # Avoid stacking handlers when the app module is imported more than once
    # (e.g. by the dev server's reloader or the test suite).
    if any(getattr(h, "_client_doc_search", False) for h in logger.handlers):
        return

    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - %(name)s:%(funcName)s:%(lineno)d - %(levelname)s - "
            "%(message)s"
        )
    )
    handler._client_doc_search = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
