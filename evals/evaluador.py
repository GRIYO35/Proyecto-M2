"""Evaluador de una respuesta: {"score": 0..10, "reason": "..."}.

No agrega una llamada nueva al LLM: combina las métricas que ya calcula el proyecto.
- faithfulness: veredicto del juez de groundedness (prompts/judge_groundedness.yaml), afirmación por afirmación;
- citas: sin citas inventadas y al menos una cita válida si la respuesta afirma algo;
- hechos clave (sólo con golden dataset): datos de la referencia presentes en la respuesta;
- rechazo: si se sabe que la pregunta está fuera de alcance, abstenerse es lo correcto.

Puntaje de una respuesta (no rechazo, pregunta con respuesta en la documentación):
    con hechos clave:  score = 10 · (0.6·faithfulness + 0.2·citas + 0.2·hechos_clave)
    sin hechos clave:  score = 10 · (0.75·faithfulness + 0.25·citas)
Faithfulness pesa más porque inventar un dato de la empresa es la falla más cara; las citas y los hechos
clave castigan respuestas sin fuente o incompletas. Rechazos: 10 si corresponde, 0 si había respuesta.

Uso (consulta en vivo: genera la respuesta y la juzga con el juez de otra familia):
    python -m evals.evaluador "¿pregunta?" [--strategy structure] [--top-k 4] [--mode hybrid]
stdout = SÓLO {"score", "reason"}. Códigos de salida como src.main.
"""

import argparse
import json
import logging
import sys

from evals.metrics import citations_valid, key_facts_score, parse_verdict
from src.generation import format_context, is_refusal, load_prompt, render

PESOS_CON_HECHOS = {"faithfulness": 0.6, "citas": 0.2, "hechos_clave": 0.2}
PESOS_SIN_HECHOS = {"faithfulness": 0.75, "citas": 0.25}
_MAX_CITADAS = 2  # afirmaciones no respaldadas que se citan textualmente en el reason


def puntuar(*, respuesta: str, veredicto: str | None, ids_citados: list[str], ids_recuperados: list[str],
            citas_descartadas: list[str] | None = None, hechos_clave: list[str] | None = None,
            fuera_de_alcance: bool | None = None) -> dict | None:
    """Calcula {score, reason} de una respuesta a partir de las métricas del proyecto.

    Args:
        respuesta: system_answer.
        veredicto: salida cruda del juez (None si es un rechazo y no se juzgó).
        ids_citados: chunk_id de chunks_related.
        ids_recuperados: chunk_id que recibió el LLM.
        citas_descartadas: citas a chunks no recuperados que generate_answer quitó (meta.invalid_citations).
        hechos_clave: del golden dataset; None si no se conoce la referencia (consulta en vivo).
        fuera_de_alcance: del golden dataset; None si no se sabe.

    Returns:
        {"score": int 0..10, "reason": str}; None si la respuesta afirma algo y el juez no devolvió
        un veredicto válido (no se inventa un puntaje).
    """
    if is_refusal(respuesta):
        if fuera_de_alcance is True:
            return {"score": 10, "reason": "Rechazo correcto: la pregunta está fuera de la documentación y el "
                                           "asistente se abstuvo sin inventar."}
        if fuera_de_alcance is False:
            return {"score": 0, "reason": "Rechazo indebido: la documentación sí tenía la respuesta "
                                          "(o parte de ella) y el asistente se abstuvo."}
        return {"score": 10, "reason": "El asistente se abstuvo: no afirma nada que no esté en la documentación. "
                                       "Sin la referencia no se puede saber si la respuesta existía."}

    if fuera_de_alcance is True:
        return {"score": 0, "reason": "Respondió una pregunta que la documentación no cubre: lo que dice no "
                                      "puede salir de los documentos oficiales."}

    afirmaciones = parse_verdict(veredicto or "")
    if afirmaciones is None:
        return None
    respaldadas = sum(a["respaldada"] for a in afirmaciones)
    faith = respaldadas / len(afirmaciones)
    no_respaldadas = [a["texto"] for a in afirmaciones if not a["respaldada"]]

    citas_ok = bool(ids_citados) and citations_valid(ids_citados, ids_recuperados) and not citas_descartadas
    hechos = key_facts_score(respuesta, hechos_clave) if hechos_clave else None

    componentes = {"faithfulness": faith, "citas": float(citas_ok)}
    pesos = PESOS_SIN_HECHOS
    if hechos is not None:
        componentes["hechos_clave"] = hechos
        pesos = PESOS_CON_HECHOS
    score = round(10 * sum(pesos[k] * v for k, v in componentes.items()))

    partes = [f"{respaldadas}/{len(afirmaciones)} afirmaciones respaldadas por el contexto"]
    if no_respaldadas:
        ejemplos = "; ".join(f"«{t}»" for t in no_respaldadas[:_MAX_CITADAS])
        extra = f" y {len(no_respaldadas) - _MAX_CITADAS} más" if len(no_respaldadas) > _MAX_CITADAS else ""
        partes.append(f"no respaldada: {ejemplos}{extra}")
    if citas_descartadas:
        partes.append(f"citó chunks que no se recuperaron ({', '.join(citas_descartadas)})")
    elif not ids_citados:
        partes.append("no cita ninguna fuente")
    else:
        partes.append(f"citas válidas ({', '.join(ids_citados)})")
    if hechos is not None:
        faltan = [h for h in hechos_clave if key_facts_score(respuesta, [h]) == 0]
        partes.append(f"hechos clave {len(hechos_clave) - len(faltan)}/{len(hechos_clave)}"
                      + (f" (falta: {', '.join(faltan)})" if faltan else ""))
    return {"score": score, "reason": ". ".join(p[0].upper() + p[1:] for p in partes) + "."}


def juzgar(respuesta: str, chunks: list, judge_llm, judge_prompt: dict | None = None) -> str:
    """Pide el veredicto de groundedness al juez: sólo contexto recuperado + respuesta.

    Args:
        respuesta: system_answer.
        chunks: los chunks que recibió el generador.
        judge_llm: LLM juez (otra familia que el generador).
        judge_prompt: prompt del juez; None = prompts/judge_groundedness.yaml.

    Returns:
        Salida cruda del juez.
    """
    prompt = judge_prompt or load_prompt("judge_groundedness")
    return judge_llm.generate(prompt["system"], render(prompt["user_template"], answer=respuesta,
                                                       context=format_context(chunks)))


def evaluar(out: dict, chunks: list, judge_llm, *, hechos_clave: list[str] | None = None,
            fuera_de_alcance: bool | None = None) -> dict | None:
    """Evalúa una respuesta completa de `responder_con_contexto`.

    Args:
        out: resultado con user_question, system_answer, chunks_related y meta.
        chunks: chunks que recibió el generador.
        judge_llm: juez; no se llama si la respuesta es un rechazo.
        hechos_clave / fuera_de_alcance: del golden, si se conocen.

    Returns:
        {"score", "reason"} (ver `puntuar`).
    """
    respuesta = out["system_answer"]
    veredicto = None if is_refusal(respuesta) or fuera_de_alcance else juzgar(respuesta, chunks, judge_llm)
    return puntuar(respuesta=respuesta, veredicto=veredicto,
                   ids_citados=[c["chunk_id"] for c in out["chunks_related"]],
                   ids_recuperados=[c.chunk_id for c in chunks],
                   citas_descartadas=out.get("meta", {}).get("invalid_citations"),
                   hechos_clave=hechos_clave, fuera_de_alcance=fuera_de_alcance)


def main(argv: list[str] | None = None) -> int:
    """CLI: responde la pregunta, la juzga e imprime {"score", "reason"}.

    Returns:
        0 ok · 1 configuración · 2 argumentos · 3 índice · 4 proveedor no disponible · 5 veredicto inválido.
    """
    from src.config import STRATEGIES
    from src.embeddings import EmbeddingConfigError, EmbeddingUnavailableError
    from src.hybrid import MODES
    from src.llm import LLMConfigError, LLMUnavailableError, get_judge_llm
    from src.service import responder_con_contexto
    from src.vector_store import EmbeddingMismatchError, IndexNotFoundError

    parser = argparse.ArgumentParser(description="Evalúa la respuesta de Nubbix Assist a una pregunta (score 0-10).")
    parser.add_argument("question")
    parser.add_argument("--strategy", choices=STRATEGIES, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    sys.stdout.reconfigure(encoding="utf-8")
    log = logging.getLogger("evaluador")

    try:
        out, chunks = responder_con_contexto(args.question, args.strategy, args.top_k, mode=args.mode)
        resultado = evaluar(out, chunks, get_judge_llm())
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
    if resultado is None:
        log.error("el juez no devolvió un veredicto válido")
        return 5
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
