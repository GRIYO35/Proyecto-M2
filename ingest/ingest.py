"""Ingesta: corpus -> chunks -> embeddings -> Chroma. Separada de la consulta.

Uso:
    python -m ingest.ingest --strategy {fixed,structure,all} [--reset] [--max-tokens N]

`--max-tokens` cambia el tope de `structure` (default 350); se usa para el experimento de
README §5 en un CHROMA_DIR aparte, así no pisa el índice de la entrega.
"""

import argparse
import logging
import sys
from pathlib import Path

from ingest.chunking import STRATEGIES, chunk_corpus
from ingest.corpus import load_corpus
from src.config import CORPUS_DIR, get_settings
from src.embeddings import EmbeddingConfigError, EmbeddingUnavailableError, get_embedder
from src.vector_store import EmbeddingMismatchError, VectorStore

log = logging.getLogger("ingest")


def build_index(strategy: str, corpus_dir: Path | str, persist_dir: Path | str, embedder, reset: bool = False,
                **params) -> int:
    """Construye o actualiza la colección de una estrategia.

    Es idempotente: re-ingestar hace upsert por chunk_id y borra los chunks que ya no
    existen, así nunca quedan duplicados ni restos de parámetros viejos.

    Args:
        strategy: "fixed" | "structure".
        corpus_dir: carpeta de los .md.
        persist_dir: carpeta del índice de Chroma.
        embedder: objeto con .model_name, .dim y .embed(list[str]).
        reset: si True, borra la colección antes (necesario para cambiar de modelo de embeddings).
        **params: parámetros de chunking (ver ingest.chunking.DEFAULT_PARAMS).

    Returns:
        Cantidad de chunks indexados.

    Raises:
        ValueError: estrategia desconocida o corpus sin chunks.
        EmbeddingMismatchError: el índice existente usa otro modelo y no se pidió reset.
    """
    chunks = chunk_corpus(load_corpus(corpus_dir), strategy, **params)
    if not chunks:
        raise ValueError(f"La estrategia {strategy} no produjo chunks")
    store = VectorStore(persist_dir, strategy)
    if reset:
        store.reset()
    elif store.exists():
        store.check_embedder(embedder)  # falla antes de gastar en embeddings
    vectors = embedder.embed([c.content for c in chunks])  # una llamada; el embedder arma los lotes
    store.upsert(chunks, vectors, embedder)
    removed = store.delete_except({c.chunk_id for c in chunks})
    if removed:
        log.info("%s: %d chunks obsoletos borrados", strategy, removed)
    return store.count()


def main(argv: list[str] | None = None) -> int:
    """CLI de ingesta.

    Args:
        argv: argumentos (None = sys.argv).

    Returns:
        Código de salida: 0 ok, 1 error de configuración o de índice.
    """
    parser = argparse.ArgumentParser(description="Indexa data/corpus en Chroma.")
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], required=True)
    parser.add_argument("--reset", action="store_true", help="borra la colección antes de indexar")
    parser.add_argument("--max-tokens", type=int, default=None, help="tope de structure (default 350; experimento)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    try:
        settings = get_settings()
        embedder = get_embedder()
        strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
        for s in strategies:
            params = {"max_tokens": args.max_tokens} if args.max_tokens and s == "structure" else {}
            n = build_index(s, CORPUS_DIR, settings.chroma_dir, embedder, reset=args.reset, **params)
            info = VectorStore(settings.chroma_dir, s).info()
            log.info("%-9s %3d chunks -> %s (%s, %d dims, %s)", s, n, f"nubbix_{s}",
                     info["embedding_model"], info["embedding_dim"], info["space"])
    except (EmbeddingConfigError, EmbeddingUnavailableError, EmbeddingMismatchError, ValueError) as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
