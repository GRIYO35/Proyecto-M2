"""Servicio de consulta: pregunta -> búsqueda híbrida -> generación con citas -> JSON.

No indexa nada: si falta el índice, falla con un error que dice cómo crearlo.
"""

import time
from pathlib import Path

from src.config import get_settings
from src.embeddings import get_embedder
from src.generation import generate_answer, load_prompt
from src.hybrid import MODES, HybridRetriever
from src.llm import get_llm, usage_since
from src.vector_store import IndexNotFoundError, VectorStore

__all__ = ["CLAVES_RESPUESTA", "IndexNotFoundError", "answer_question", "respuesta_publica", "responder_con_contexto"]

# Contrato de la consigna: la respuesta que ve el usuario tiene exactamente estas claves.
CLAVES_RESPUESTA = ("user_question", "system_answer", "chunks_related")


def respuesta_publica(out: dict) -> dict:
    """Deja sólo las claves del contrato (sin `meta`, que va al registro de consultas).

    Args:
        out: resultado completo de `answer_question`.

    Returns:
        {user_question, system_answer, chunks_related}.
    """
    return {k: out[k] for k in CLAVES_RESPUESTA}


def answer_question(
    question: str,
    strategy: str | None = None,
    top_k: int | None = None,
    *,
    persist_dir: Path | str | None = None,
    embedder=None,
    llm=None,
    mode: str = "hybrid",
) -> dict:
    """Responde una pregunta con el contrato de Nubbix Assist (ver `responder_con_contexto`)."""
    out, _ = responder_con_contexto(question, strategy, top_k, persist_dir=persist_dir, embedder=embedder,
                                    llm=llm, mode=mode)
    return out


def responder_con_contexto(
    question: str,
    strategy: str | None = None,
    top_k: int | None = None,
    *,
    persist_dir: Path | str | None = None,
    embedder=None,
    llm=None,
    mode: str = "hybrid",
) -> tuple[dict, list]:
    """Responde una pregunta y devuelve también los chunks que recibió el LLM (para el evaluador).

    Args:
        question: pregunta del usuario.
        strategy: colección a consultar; None = STRATEGY.
        top_k: chunks que recibe el LLM; None = TOP_K.
        persist_dir: carpeta del índice; None = CHROMA_DIR.
        embedder: el mismo modelo de la ingesta; None = EMBEDDING_PROVIDER.
        llm: generador; None = LLM_PROVIDER.
        mode: "hybrid" | "vector" | "lexical".

    Returns:
        (out, chunks): out = {user_question, system_answer, chunks_related, meta}. `meta` trae la configuración,
        los chunks recuperados (citados o no), uso y costo de cada llamada al LLM y latencias.
        Es para el registro y el modo detallado: al usuario se le muestra `respuesta_publica(out)`.

    Raises:
        ValueError: pregunta vacía o modo inválido.
        IndexNotFoundError: no existe el índice de la estrategia.
        EmbeddingMismatchError: el embedder no es el del índice.
        LLMConfigError / LLMUnavailableError: problemas del LLM.
        EmbeddingUnavailableError: no se pudo embeber la pregunta tras los reintentos.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("La pregunta está vacía.")
    if mode not in MODES:
        raise ValueError(f"Modo desconocido {mode!r}; opciones: {', '.join(MODES)}")
    settings = get_settings()
    strategy = strategy or settings.strategy
    top_k = top_k or settings.top_k
    persist_dir = Path(persist_dir) if persist_dir is not None else settings.chroma_dir

    # Se chequea antes de abrir Chroma: abrirlo crearía una base vacía en una carpeta equivocada.
    if not persist_dir.exists() or not VectorStore(persist_dir, strategy).exists():
        raise IndexNotFoundError(
            f"No existe el índice '{strategy}' en {persist_dir}. Corré: python -m ingest.ingest --strategy {strategy}"
        )

    embedder = embedder or get_embedder()
    llm = llm or get_llm()
    t0 = time.perf_counter()
    retriever = HybridRetriever(persist_dir, strategy, embedder)
    emb_tokens_before = getattr(embedder, "tokens_used", 0)
    chunks = retriever.search(question, top_k=top_k, mode=mode)
    t1 = time.perf_counter()

    n_calls = len(getattr(llm, "calls_log", []))
    prompt = load_prompt("generation")
    out = generate_answer(question, chunks, llm, prompt)
    t2 = time.perf_counter()

    calls = usage_since(llm, n_calls)
    cited = {c["chunk_id"] for c in out["chunks_related"]}
    out["meta"].update({
        "strategy": strategy,
        "mode": mode,
        "top_k": top_k,
        "embedding_model": embedder.model_name,
        "embedding_tokens": getattr(embedder, "tokens_used", 0) - emb_tokens_before,
        "retrieved": [
            {"chunk_id": c.chunk_id, "score": c.score, "vector_rank": c.vector_rank,
             "lexical_rank": c.lexical_rank, "similarity": c.similarity, "cited": c.chunk_id in cited}
            for c in chunks
        ],
        "llm_calls": calls,
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "latency_retrieval_s": round(t1 - t0, 4),
        "latency_generation_s": round(t2 - t1, 4),
        "latency_total_s": round(t2 - t0, 4),
    })
    return out, chunks
