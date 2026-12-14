"""Métricas de evaluación de Nubbix Assist (definiciones de la Clase 5).

Retrieval: se mide por EVIDENCIA textual, no por chunk_id: un chunk es útil si contiene
completa alguna alternativa de alguna pieza de evidencia. Así las métricas valen igual
para cualquier estrategia de chunking.

Generación: faithfulness (veredicto del juez), hechos clave y validez de citas.
"""

import json
import re


def normalize(text: str) -> str:
    """Minúsculas y espacios colapsados (no saca tildes: la evidencia es copia textual).

    Args:
        text: texto a normalizar.

    Returns:
        Texto normalizado.
    """
    return re.sub(r"\s+", " ", text).strip().lower()


def covers(chunk_text: str, piece: list[str]) -> bool:
    """Si el chunk contiene completa alguna alternativa de la pieza de evidencia.

    Args:
        chunk_text: contenido del chunk.
        piece: alternativas textuales de una misma pieza de evidencia.

    Returns:
        True si alguna alternativa aparece (normalizada) en el chunk.
    """
    text = normalize(chunk_text)
    return any(normalize(alt) in text for alt in piece)


def retrieval_metrics(retrieved_texts: list[str], evidence: list[list[str]], k: int) -> dict | None:
    """Precision@k, recall@k, hit@k y reciprocal rank de una pregunta.

    Args:
        retrieved_texts: contenidos recuperados, en orden de ranking.
        evidence: piezas de evidencia (cada una, lista de alternativas).
        k: corte; precision se divide por k aunque vengan menos chunks.

    Returns:
        dict(precision, recall, hit, rr), o None si la pregunta no tiene evidencia
        (fuera de alcance: el retrieval no se puede medir).
    """
    if not evidence:
        return None
    top = retrieved_texts[:k]
    useful = [any(covers(t, p) for p in evidence) for t in top]
    covered = sum(any(covers(t, p) for t in top) for p in evidence)
    first = next((i for i, u in enumerate(useful, start=1) if u), None)
    return {
        "precision": sum(useful) / k,
        "recall": covered / len(evidence),
        "hit": first is not None,
        "rr": 1.0 / first if first else 0.0,
    }


def parse_verdict(text: str) -> list[dict] | None:
    """Afirmaciones del veredicto del juez.

    Args:
        text: salida del juez, {"afirmaciones":[{"texto":..., "respaldada": bool}]}, con o sin ```json.

    Returns:
        Lista de {"texto", "respaldada"}; None si no hay afirmaciones (abstención) o el JSON es inválido.
    """
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text or "", flags=re.IGNORECASE)
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    claims = data.get("afirmaciones") if isinstance(data, dict) else None
    if not isinstance(claims, list) or not claims:
        return None
    if not all(isinstance(c, dict) and isinstance(c.get("respaldada"), bool) for c in claims):
        return None
    return claims


def faithfulness_from_verdict(text: str) -> float | None:
    """Fracción de afirmaciones respaldadas según el veredicto del juez.

    Args:
        text: salida del juez (ver `parse_verdict`).

    Returns:
        Fracción en [0, 1]; None si no hay afirmaciones (abstención) o el JSON es inválido:
        nunca se inventa un puntaje.
    """
    claims = parse_verdict(text)
    if claims is None:
        return None
    return sum(c["respaldada"] for c in claims) / len(claims)


def key_facts_score(answer: str, facts: list[str]) -> float | None:
    """Fracción de hechos clave que aparecen (normalizados) en la respuesta.

    Args:
        answer: respuesta generada.
        facts: hechos clave del golden ("$45,000", "15 días"...).

    Returns:
        Fracción en [0, 1]; None si la pregunta no tiene hechos clave.
    """
    if not facts:
        return None
    text = normalize(answer)
    return sum(normalize(f) in text for f in facts) / len(facts)


def citations_valid(cited_ids: list[str], retrieved_ids: list[str]) -> bool:
    """Si todas las citas apuntan a chunks que efectivamente se recuperaron.

    Args:
        cited_ids: ids citados por la respuesta.
        retrieved_ids: ids que recibió el LLM.

    Returns:
        True si no hay citas inventadas (sin citas también es True).
    """
    return set(cited_ids) <= set(retrieved_ids)


def aggregate(rows: list[dict | None]) -> dict:
    """Promedio de cada métrica ignorando None (bool cuenta como 0/1).

    Args:
        rows: métricas por pregunta (filas None se descartan, p. ej. fuera de alcance).

    Returns:
        {métrica: promedio | None si no hubo ningún valor, ..., "n": filas usadas}.
    """
    used = [r for r in rows if r is not None]
    keys = [k for r in used for k in r if k != "n"]
    out: dict = {}
    for key in dict.fromkeys(keys):
        values = [float(r[key]) for r in used if r.get(key) is not None]
        out[key] = sum(values) / len(values) if values else None
    out["n"] = len(used)
    return out
