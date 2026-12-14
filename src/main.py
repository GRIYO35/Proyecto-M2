"""CLI de consulta de Nubbix Assist.

Uso:
    python -m src.main "¿pregunta?" [--strategy fixed|structure] [--top-k N] [--mode hybrid|vector|lexical] [--verbose]

stdout = SÓLO el JSON de la respuesta, con exactamente las claves del contrato
(user_question, system_answer, chunks_related); logs y errores van a stderr.
El detalle de cada consulta (`meta`: chunks recuperados, citas descartadas, costo, latencias) se agrega
a logs/consultas.jsonl; con --verbose también se imprime en stderr.
Códigos de salida: 0 ok · 1 configuración (API key, provider) · 2 argumentos o pregunta inválida ·
3 índice inexistente o de otro modelo de embeddings · 4 proveedor (LLM o embeddings) no disponible tras los reintentos.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import ROOT, STRATEGIES
from src.embeddings import EmbeddingConfigError, EmbeddingUnavailableError
from src.hybrid import MODES
from src.llm import LLMConfigError, LLMUnavailableError
from src.service import answer_question, respuesta_publica
from src.vector_store import EmbeddingMismatchError, IndexNotFoundError

LOG_CONSULTAS = ROOT / "logs" / "consultas.jsonl"


def registrar_consulta(out: dict, path: Path | None = None) -> None:
    """Agrega la consulta completa (con `meta`) al registro jsonl. Si no se puede escribir, sólo avisa.

    Args:
        out: resultado completo de `answer_question`.
        path: archivo del registro; None = LOG_CONSULTAS.
    """
    path = path or LOG_CONSULTAS
    record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **out}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        logging.getLogger("main").warning("no se pudo escribir el registro %s: %s", path, e)


def main(argv: list[str] | None = None) -> int:
    """Ejecuta una consulta e imprime el JSON.

    Args:
        argv: argumentos (None = sys.argv).

    Returns:
        Código de salida (ver docstring del módulo).
    """
    parser = argparse.ArgumentParser(description="Consulta a Nubbix Assist.")
    parser.add_argument("question", help="pregunta en lenguaje natural")
    parser.add_argument("--strategy", choices=STRATEGIES, default=None, help="default: STRATEGY del .env")
    parser.add_argument("--top-k", type=int, default=None, help="default: TOP_K del .env")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--verbose", action="store_true", help="imprime `meta` (detalle de la consulta) en stderr")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    sys.stdout.reconfigure(encoding="utf-8")
    log = logging.getLogger("main")

    try:
        out = answer_question(args.question, args.strategy, args.top_k, mode=args.mode)
    except (IndexNotFoundError, EmbeddingMismatchError) as e:
        log.error("%s", e)
        return 3
    except (LLMConfigError, EmbeddingConfigError) as e:
        log.error("%s", e)
        return 1
    except (LLMUnavailableError, EmbeddingUnavailableError) as e:
        log.error("%s", e)
        return 4
    except ValueError as e:
        log.error("%s", e)
        return 2
    registrar_consulta(out)
    if args.verbose:
        print(json.dumps({"meta": out["meta"]}, ensure_ascii=False, indent=2), file=sys.stderr)
    print(json.dumps(respuesta_publica(out), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
