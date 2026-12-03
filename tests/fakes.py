import hashlib
import math
import threading
from collections.abc import Sequence

from src.services.ai.embedding import Embedder, Vector
from src.services.ai.llm import LLMClient
from src.services.search.text import terms

DIMENSION = 384


class FakeEmbedder(Embedder):
    """
    Deterministic bag-of-words embedder: each stemmed term is hashed to one
    dimension. Texts sharing words are similar, unrelated texts are orthogonal.
    Lets tests exercise storage and ranking without downloading a model.
    """

    @property
    def dimension(self) -> int:
        return DIMENSION

    def _embed(self, text: str) -> Vector:
        vector = [0.0] * DIMENSION
        for term in terms(text):
            index = int(hashlib.md5(term.encode()).hexdigest(), 16) % DIMENSION
            vector[index] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:
            # pgvector cannot compute a cosine distance for the zero vector.
            vector[0], norm = 1.0, 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)


class FakeLLM(LLMClient):
    """
    Records every call and answers "Summary of: <first words of the text>".
    `error` makes every call raise it instead.
    """

    def __init__(self, model: str = "fake-llm", error: Exception | None = None):
        self._model = model
        self.error = error
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self._model

    def complete(self, system: str, user: str) -> str:
        with self._lock:
            self.calls.append((system, user))
        if self.error is not None:
            raise self.error
        text = user.split("<document>\n", 1)[-1].removesuffix("\n</document>")
        return "Summary of: " + " ".join(text.split()[:8])
