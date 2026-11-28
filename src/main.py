"""CLI de consulta de Nubbix Assist.

Uso:
    python -m src.main "¿pregunta?" [--strategy fixed|structure] [--top-k N] [--mode hybrid|vector|lexical]

stdout = SÓLO el JSON de la respuesta; logs y errores van a stderr.
Códigos de salida: 0 ok · 1 configuración (API key, provider) · 2 argumentos o pregunta inválida ·
3 índice inexistente o de otro modelo de embeddings · 4 proveedor (LLM o embeddings) no disponible tras los reintentos.
"""

import argparse
import json
import logging
import sys

from src.embeddings import EmbeddingConfigError, EmbeddingUnavailableError
from src.hybrid import MODES
from src.llm import LLMConfigError, LLMUnavailableError
from src.service import answer_question
from src.vector_store import EmbeddingMismatchError, IndexNotFoundError

STRATEGIES = ("fixed", "structure")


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
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
