class DomainError(Exception):
    """Base class for errors raised by the service layer."""


class NotFoundError(DomainError):
    def __init__(self, resource: str, id: str):
        super().__init__(f"{resource} {id} not found.")
        self.resource = resource
        self.id = id


class ConflictError(DomainError):
    pass


class ServiceUnavailableError(DomainError):
    """A feature can't be served right now: not configured, or rate-limited."""

    def __init__(self, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class UpstreamError(DomainError):
    """An external dependency (e.g. the LLM endpoint) failed."""


class UpstreamTimeoutError(UpstreamError):
    """An external dependency (e.g. the LLM endpoint) did not answer in time."""
