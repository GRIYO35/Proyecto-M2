"""Embedders: OpenAI (producción), local (sentence-transformers, opcional) y fake (tests/offline).

Todos cumplen el mismo protocolo, así la ingesta y la consulta no saben cuál usan:
    .model_name: str    .dim: int    .embed(texts: list[str]) -> list[list[float]]
"""

import hashlib
import logging
import math
import os
import re
import time
import unicodedata
from typing import Protocol

from src.config import get_settings

log = logging.getLogger("embeddings")

OPENAI_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}
LOCAL_DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    """Protocolo común de los embedders."""

    model_name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Un vector por texto, en el mismo orden."""
        ...


class EmbeddingConfigError(RuntimeError):
    """Falta una clave, una librería o el proveedor no existe."""


class EmbeddingUnavailableError(RuntimeError):
    """No se pudo contactar al proveedor de embeddings después de todos los reintentos."""


class FakeEmbedder:
    """Embedder determinista sin red: bolsa de palabras hasheada a `dim` posiciones, normalizada.

    No entiende sinónimos (sólo coincidencias de palabras), pero alcanza para probar todo el
    pipeline offline y de forma reproducible.
    """

    model_name = "fake-hash-embedder"

    def __init__(self, dim: int = 256):
        """Args:
        dim: dimensión de los vectores.
        """
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        """Vector normalizado (norma 1) de un texto."""
        v = [0.0] * self.dim
        plain = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
        for token in re.findall(r"\w+", plain):
            v[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Args:
            texts: textos a embeber.

        Returns:
            Un vector por texto; el mismo texto da siempre el mismo vector.
        """
        return [self._vector(t) for t in texts]


class OpenAIEmbedder:
    """Embeddings de OpenAI (por defecto text-embedding-3-small, 1536 dims)."""

    def __init__(self, model_name: str = "text-embedding-3-small", batch_size: int = 100):
        """Crea el cliente.

        Args:
            model_name: modelo de embeddings de OpenAI.
            batch_size: textos por request.

        Raises:
            EmbeddingConfigError: si falta OPENAI_API_KEY o el modelo no es conocido.
        """
        if not os.getenv("OPENAI_API_KEY"):
            raise EmbeddingConfigError("Falta OPENAI_API_KEY en el .env (EMBEDDING_PROVIDER=openai).")
        if model_name not in OPENAI_DIMS:
            raise EmbeddingConfigError(f"Modelo de embeddings desconocido: {model_name!r}; opciones: {list(OPENAI_DIMS)}")
        import openai

        self.model_name = model_name
        self.dim = OPENAI_DIMS[model_name]
        self.batch_size = batch_size
        self.tokens_used = 0  # acumulado, para estimar costo
        self._openai = openai
        # max_retries=0: los reintentos con backoff son los mismos que los del LLM (src/llm.py).
        self._client = openai.OpenAI(max_retries=0, timeout=30)

    def _create(self, batch: list[str]):
        """Una request de embeddings con reintentos y backoff exponencial ante fallas transitorias.

        Raises:
            EmbeddingConfigError: si la API rechaza la request (4xx que no sea 429).
            EmbeddingUnavailableError: si se agotan los intentos (red, rate limit o 5xx).
        """
        from src.llm import MAX_ATTEMPTS, backoff_wait

        oa = self._openai
        for attempt in range(MAX_ATTEMPTS):
            try:
                return self._client.embeddings.create(model=self.model_name, input=batch)
            except oa.APIStatusError as e:
                if e.status_code != 429 and e.status_code < 500:
                    raise EmbeddingConfigError(f"OpenAI rechazó la request de embeddings ({e.status_code}): {e.message}") from e
                error = e
            except oa.APIConnectionError as e:  # incluye timeouts
                error = e
            if attempt == MAX_ATTEMPTS - 1:
                raise EmbeddingUnavailableError(
                    f"no se pudo contactar al proveedor openai (embeddings) después de {MAX_ATTEMPTS} intentos; "
                    f"último error: {error}"
                ) from error
            wait = backoff_wait(attempt, None)
            log.warning("[embeddings] intento %d/%d falló (%s); reintento en %.1fs", attempt + 1, MAX_ATTEMPTS, error, wait)
            time.sleep(wait)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embebe en lotes de `batch_size`.

        Args:
            texts: textos no vacíos (la API rechaza strings vacíos).

        Returns:
            Un vector por texto, en el orden de entrada.

        Raises:
            ValueError: si algún texto está vacío.
        """
        if any(not t.strip() for t in texts):
            raise ValueError("No se pueden embeber textos vacíos.")
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._create(texts[i : i + self.batch_size])
            # cada item trae su `index`: se ordena en vez de asumir que vienen en orden
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
            self.tokens_used += resp.usage.prompt_tokens
        return vectors


class LocalEmbedder:
    """sentence-transformers local (opcional, no viene en requirements.txt)."""

    def __init__(self, model_name: str = LOCAL_DEFAULT_MODEL):
        """Carga el modelo; importa la librería recién acá para no exigirla si no se usa.

        Args:
            model_name: modelo de sentence-transformers.

        Raises:
            EmbeddingConfigError: si sentence-transformers no está instalado.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbeddingConfigError(
                "EMBEDDING_PROVIDER=local requiere sentence-transformers: pip install sentence-transformers"
            ) from e
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Args:
            texts: textos a embeber.

        Returns:
            Vectores normalizados, uno por texto.
        """
        return self._model.encode(texts, normalize_embeddings=True).tolist()


def get_embedder(provider: str | None = None) -> Embedder:
    """Crea el embedder configurado.

    Args:
        provider: "openai" | "local" | "fake"; si es None se lee EMBEDDING_PROVIDER.

    Returns:
        El embedder.

    Raises:
        EmbeddingConfigError: proveedor desconocido, o falta clave/librería.
    """
    settings = get_settings()
    provider = provider or settings.embedding_provider
    if provider == "fake":
        return FakeEmbedder()
    if provider == "openai":
        return OpenAIEmbedder(settings.embedding_model)
    if provider == "local":
        model = settings.embedding_model if not settings.embedding_model.startswith("text-embedding") else LOCAL_DEFAULT_MODEL
        return LocalEmbedder(model)
    raise EmbeddingConfigError(f"EMBEDDING_PROVIDER desconocido: {provider!r}; opciones: openai, local, fake")
