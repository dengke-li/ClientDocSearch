"""
Text embeddings.

`FastEmbedEmbedder` runs a Hugging Face model through ONNX Runtime (via
`fastembed`), so no PyTorch install is needed. The model is downloaded on first
use and cached; the Docker image bakes it in at build time.
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from threading import Lock

logger = logging.getLogger(__name__)

type Vector = list[float]


class Embedder(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    @abstractmethod
    def embed_query(self, text: str) -> Vector: ...


class FastEmbedEmbedder(Embedder):
    def __init__(
        self,
        model_name: str,
        dimension: int,
        query_prefix: str = "",
        document_prefix: str = "",
        cache_dir: str | None = None,
    ):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.cache_dir = cache_dir
        self._dimension = dimension
        self._model = None
        self._lock = Lock()

    @property
    def dimension(self) -> int:
        return self._dimension

    def _load(self):
        # Loaded lazily (and once) so importing the app stays cheap.
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    logger.info(f"Loading embedding model {self.model_name}.")
                    self._model = TextEmbedding(
                        self.model_name, cache_dir=self.cache_dir
                    )
        return self._model

    def warm_up(self) -> None:
        vector = self.embed_query("warm up")
        if len(vector) != self._dimension:
            raise ValueError(
                f"Model {self.model_name} produces {len(vector)}-dimensional "
                f"vectors; {self._dimension} configured."
            )

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        model = self._load()
        return [
            v.tolist() for v in model.embed([self.document_prefix + t for t in texts])
        ]

    def embed_query(self, text: str) -> Vector:
        return next(iter(self._load().embed([self.query_prefix + text]))).tolist()
