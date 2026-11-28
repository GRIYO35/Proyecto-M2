"""Búsqueda híbrida: vectorial (Chroma) + léxica (BM25) fusionadas con Reciprocal Rank Fusion.

RRF usa sólo las posiciones, no los puntajes: la similitud coseno (0..1) y BM25 (sin tope)
no son comparables, y sumarlos exigiría normalizar y elegir pesos. Con RRF un chunk que
aparece bien rankeado en ambos buscadores le gana a uno que es 1° en uno solo.
"""

from dataclasses import dataclass
from pathlib import Path

from src.lexical import BM25Index
from src.vector_store import VectorStore

MODES = ("hybrid", "vector", "lexical")
RRF_K = 60


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank(d)), con rank desde 1.

    Args:
        rankings: listas de chunk_id, cada una ordenada de mejor a peor.
        k: constante de suavizado (60, como en el paper y en la clase).

    Returns:
        (chunk_id, score) de mayor a menor; empates por chunk_id para que sea determinista.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


@dataclass
class RetrievedChunk:
    """Un chunk devuelto por la búsqueda.

    `score` depende del modo: RRF en hybrid (0.0125 a 0.0328 con k=60 y 20 candidatos), coseno en
    vector, puntaje BM25 en lexical. Los rank son la posición (desde 1) en cada buscador, o
    None si no estuvo entre sus candidatos.
    """

    chunk_id: str
    source: str
    section: str
    strategy: str
    content: str
    score: float
    vector_rank: int | None = None
    lexical_rank: int | None = None
    similarity: float | None = None


class HybridRetriever:
    """Busca en la colección de una estrategia con los modos hybrid, vector o lexical."""

    def __init__(self, persist_dir: Path | str, strategy: str, embedder, candidates: int = 20, rrf_k: int = RRF_K,
                 stem: bool = False):
        """Abre el índice y arma BM25 en memoria con sus chunks (no embebe ni reindexa).

        Args:
            persist_dir: carpeta del índice de Chroma.
            strategy: estrategia de chunking a consultar.
            embedder: el mismo modelo con que se indexó.
            candidates: cuántos resultados trae cada buscador antes de fusionar.
            rrf_k: constante de RRF.
            stem: BM25 con stemming (experimento descartado, ver README §6; apagado por defecto).

        Raises:
            IndexNotFoundError: si no existe la colección.
            EmbeddingMismatchError: si el embedder no coincide con el del índice.
        """
        self.strategy = strategy
        self.embedder = embedder
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.store = VectorStore(persist_dir, strategy)
        self.store.check_embedder(embedder)
        self.records = {r["chunk_id"]: r for r in self.store.get_all()}
        self.bm25 = BM25Index(list(self.records.values()), stem=stem)

    def _to_chunk(self, cid: str, score: float, vrank, lrank, sim) -> RetrievedChunk:
        """Arma un RetrievedChunk con el contenido y la metadata del índice."""
        rec = self.records[cid]
        meta = rec["metadata"]
        return RetrievedChunk(cid, meta["source"], meta["section"], self.strategy, rec["content"],
                              float(score), vrank, lrank, sim)

    def search(self, query: str, top_k: int, mode: str = "hybrid") -> list[RetrievedChunk]:
        """Busca los `top_k` chunks más relevantes.

        Args:
            query: pregunta del usuario.
            top_k: cantidad de chunks a devolver.
            mode: "hybrid" (RRF de ambos), "vector" o "lexical".

        Returns:
            Chunks ordenados por score descendente (sin repetidos).

        Raises:
            ValueError: modo desconocido o top_k < 1.
        """
        if mode not in MODES:
            raise ValueError(f"Modo desconocido {mode!r}; opciones: {', '.join(MODES)}")
        if top_k < 1:
            raise ValueError(f"top_k tiene que ser >= 1: {top_k}")
        n = max(self.candidates, top_k)

        vector: list[tuple[str, float]] = []
        if mode in ("hybrid", "vector"):
            vector = self.store.query(self.embedder.embed([query])[0], n)
        lexical = self.bm25.search(query, n) if mode in ("hybrid", "lexical") else []

        vrank = {cid: i for i, (cid, _) in enumerate(vector, start=1)}
        lrank = {cid: i for i, (cid, _) in enumerate(lexical, start=1)}
        sims = dict(vector)

        if mode == "vector":
            ranked = vector
        elif mode == "lexical":
            ranked = lexical
        else:
            ranked = rrf([[c for c, _ in vector], [c for c, _ in lexical]], k=self.rrf_k)
        return [self._to_chunk(cid, s, vrank.get(cid), lrank.get(cid), sims.get(cid)) for cid, s in ranked[:top_k]]
