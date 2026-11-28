"""Índice vectorial en Chroma persistente: una colección `nubbix_{strategy}` por estrategia.

Los embeddings los calcula el proyecto (`embedding_function=None`): así el modelo es
explícito y el mismo en la ingesta y en la consulta. El modelo y la dimensión quedan en la
metadata de la colección y se validan al consultar: mezclar modelos no da error en Chroma,
sólo resultados basura.
"""

import logging
import warnings
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

log = logging.getLogger("vector_store")

SPACE = "cosine"
# Candidatos que explora HNSW al consultar. Con 18-24 chunks por colección, 100 hace la búsqueda
# exacta en la práctica. Es el default de Chroma 1.5.9, pero se fija explícito para no depender de él.
# Se aplica al crear la colección (cambiarlo requiere --reset).
EF_SEARCH = 100
HNSW_CONFIG = {"space": SPACE, "ef_search": EF_SEARCH}


class IndexNotFoundError(RuntimeError):
    """La colección de la estrategia no existe: hay que correr la ingesta."""


class EmbeddingMismatchError(RuntimeError):
    """El embedder de la consulta no es el que se usó para construir el índice."""


class VectorStore:
    """Colección de Chroma de una estrategia de chunking."""

    def __init__(self, persist_dir: Path | str, strategy: str):
        """Abre (sin crear) la colección de `strategy` en `persist_dir`.

        Args:
            persist_dir: carpeta del índice persistente.
            strategy: estrategia de chunking ("fixed" | "structure").
        """
        self.persist_dir = Path(persist_dir)
        self.strategy = strategy
        self.name = f"nubbix_{strategy}"
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )

    # ------------------------------------------------------------ helpers
    def exists(self) -> bool:
        """True si la colección ya fue creada por la ingesta."""
        return self.name in {c.name for c in self._client.list_collections()}

    def _collection(self):
        """La colección existente.

        Raises:
            IndexNotFoundError: si no existe.
        """
        if not self.exists():
            raise IndexNotFoundError(
                f"No existe el índice '{self.name}' en {self.persist_dir}. "
                f"Corré: python -m ingest.ingest --strategy {self.strategy}"
            )
        return self._client.get_collection(self.name)

    # ------------------------------------------------------------ escritura
    def reset(self) -> None:
        """Borra la colección (si existe)."""
        if self.exists():
            self._client.delete_collection(self.name)

    def upsert(self, chunks: list, vectors: list[list[float]], embedder) -> None:
        """Inserta o actualiza chunks con sus vectores.

        Args:
            chunks: objetos con chunk_id, content y metadata (ver ingest.chunking.Chunk).
            vectors: un vector por chunk, en el mismo orden.
            embedder: el que generó los vectores (se registra su modelo y dimensión).

        Raises:
            ValueError: si chunks y vectores no tienen el mismo largo o hay ids repetidos.
            EmbeddingMismatchError: si la colección ya existe con otro modelo/dimensión.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks pero {len(vectors)} vectores")
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("Hay chunk_id repetidos")
        if self.exists():
            self.check_embedder(embedder)
        col = self._client.get_or_create_collection(
            self.name,
            configuration={"hnsw": dict(HNSW_CONFIG)},
            embedding_function=None,
            metadata={"strategy": self.strategy, "embedding_model": embedder.model_name, "embedding_dim": embedder.dim},
        )
        col.upsert(ids=ids, embeddings=vectors, documents=[c.content for c in chunks], metadatas=[c.metadata for c in chunks])

    def delete_except(self, keep_ids: set[str]) -> int:
        """Borra los chunks que ya no existen (p. ej. tras cambiar los parámetros de chunking).

        Args:
            keep_ids: ids vigentes.

        Returns:
            Cantidad de chunks borrados.
        """
        stale = [i for i in self._collection().get(include=[])["ids"] if i not in keep_ids]
        if stale:
            self._collection().delete(ids=stale)
        return len(stale)

    # ------------------------------------------------------------ lectura
    def count(self) -> int:
        """Chunks indexados (0 si la colección no existe)."""
        return self._collection().count() if self.exists() else 0

    def info(self) -> dict:
        """Estrategia, métrica, modelo, dimensión y cantidad de chunks del índice.

        Raises:
            IndexNotFoundError: si no existe.
        """
        col = self._collection()
        meta = col.metadata or {}
        with warnings.catch_warnings():
            # Chroma avisa "legacy embedding function config" porque usamos embedding_function=None (a propósito)
            warnings.simplefilter("ignore", DeprecationWarning)
            hnsw = (col.configuration or {}).get("hnsw", {})
        return {
            "strategy": meta.get("strategy", self.strategy),
            "space": hnsw.get("space", SPACE),
            "ef_search": hnsw.get("ef_search"),
            "embedding_model": meta.get("embedding_model"),
            "embedding_dim": meta.get("embedding_dim"),
            "count": col.count(),
        }

    def check_embedder(self, embedder) -> None:
        """Verifica que `embedder` sea el mismo modelo y dimensión con que se indexó.

        Raises:
            EmbeddingMismatchError: si no coinciden.
            IndexNotFoundError: si el índice no existe.
        """
        info = self.info()
        if (info["embedding_model"], info["embedding_dim"]) != (embedder.model_name, embedder.dim):
            raise EmbeddingMismatchError(
                f"El índice '{self.name}' se construyó con {info['embedding_model']} ({info['embedding_dim']} dims) "
                f"y se está usando {embedder.model_name} ({embedder.dim} dims). "
                f"Reindexá con: python -m ingest.ingest --strategy {self.strategy} --reset"
            )

    def query(self, vector: list[float], n: int) -> list[tuple[str, float]]:
        """Los `n` chunks más similares a `vector`.

        Args:
            vector: embedding de la consulta.
            n: cantidad de resultados (se recorta a los chunks disponibles).

        Returns:
            Lista de (chunk_id, similitud coseno = 1 - distancia), de mayor a menor y sin
            repetidos. Si Chroma devuelve algo desordenado, repetido o incompleto, se corrige
            el orden y los repetidos, y se deja un warning con el detalle.

        Raises:
            EmbeddingMismatchError: si la dimensión del vector no es la del índice.
        """
        col = self._collection()
        dim = (col.metadata or {}).get("embedding_dim")
        if dim is not None and len(vector) != dim:
            raise EmbeddingMismatchError(f"Vector de {len(vector)} dims contra un índice de {dim} dims")
        n = min(n, col.count())
        if n == 0:
            return []
        res = col.query(query_embeddings=[vector], n_results=n, include=["distances"])
        raw = [(cid, 1.0 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]

        best: dict[str, float] = {}
        for cid, sim in raw:  # si un id viene repetido, se queda con su mejor similitud
            best[cid] = max(sim, best.get(cid, float("-inf")))
        clean = sorted(best.items(), key=lambda x: (-x[1], x[0]))

        sims = [s for _, s in raw]
        problems = []
        if len(raw) < n:
            problems.append("incompleto")
        if len(best) < len(raw):
            problems.append("duplicados")
        if sims != sorted(sims, reverse=True):
            problems.append("desordenado")
        if problems:
            log.warning("Chroma devolvió un resultado %s en '%s': pedidos=%d recibidos=%d únicos=%d ids=%s",
                        "/".join(problems), self.name, n, len(raw), len(best), [c for c, _ in raw])
        return clean

    def get_all(self) -> list[dict]:
        """Todos los chunks (para BM25 y para armar el contexto), en orden de documento.

        Returns:
            Lista de dict(chunk_id, content, metadata).
        """
        data = self._collection().get(include=["documents", "metadatas"])
        records = [
            {"chunk_id": cid, "content": doc, "metadata": meta}
            for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        return sorted(records, key=lambda r: (r["metadata"].get("source", ""), r["metadata"].get("chunk_index", 0)))
