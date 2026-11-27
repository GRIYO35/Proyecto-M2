"""Generación de la respuesta con citas y rechazo honesto.

El LLM recibe la pregunta y los chunks recuperados (cada uno con su id) y cita cada dato
como [chunk_id]. Las citas se leen del texto: así no pueden desalinearse de lo que la
respuesta dice. Citas a ids que no estaban en el contexto se quitan y se registran.
"""

import re
import unicodedata
from pathlib import Path

import yaml

from src.config import PROMPTS_DIR

REFUSAL_PHRASE = "No encontré esa información en la documentación oficial de Nubbix."

_CHUNK_ID = r"[a-z_]+\.md_\d+"
_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_ID = re.compile(rf"^\s*({_CHUNK_ID})\s*$")


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> dict:
    """Lee `prompts/{name}.yaml`.

    Args:
        name: nombre del prompt sin extensión ("generation", "judge_groundedness").
        prompts_dir: carpeta de prompts.

    Returns:
        Dict con al menos version, system y user_template.

    Raises:
        FileNotFoundError: si no existe el archivo.
        ValueError: si faltan claves obligatorias.
    """
    data = yaml.safe_load((prompts_dir / f"{name}.yaml").read_text(encoding="utf-8"))
    missing = {"version", "system", "user_template"} - set(data or {})
    if missing:
        raise ValueError(f"prompts/{name}.yaml sin las claves {sorted(missing)}")
    return data


def render(template: str, **values: str) -> str:
    """Reemplaza `{nombre}` por su valor (sin str.format: el texto puede traer llaves).

    Args:
        template: plantilla con placeholders `{nombre}`.
        **values: valores a insertar.

    Returns:
        La plantilla con los valores.
    """
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


def format_context(chunks: list) -> str:
    """Arma el contexto para el LLM: cada chunk precedido por su id entre corchetes.

    Args:
        chunks: RetrievedChunk (o cualquier objeto con chunk_id, source, section, content), en orden.

    Returns:
        Bloques "[id] (fuente · sección)\\ncontenido" separados por una línea en blanco.
    """
    return "\n\n".join(f"[{c.chunk_id}] ({c.source} · {c.section})\n{c.content.strip()}" for c in chunks)


def extract_citations(text: str) -> list[str]:
    """Ids citados como [id] o [id1, id2], sin repetir y en orden de aparición.

    Args:
        text: respuesta del LLM.

    Returns:
        Lista de chunk_id; lo que esté entre corchetes y no tenga forma de id se ignora.
    """
    seen: list[str] = []
    for group in _BRACKET.findall(text):
        for part in group.split(","):
            m = _ID.match(part)
            if m and m.group(1) not in seen:
                seen.append(m.group(1))
    return seen


def _normalize(text: str) -> str:
    """Minúsculas, sin tildes, espacios colapsados y sin puntuación final."""
    plain = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", plain).strip().rstrip(".!¡ ").strip()


def is_refusal(text: str) -> bool:
    """True sólo si el texto ES la frase de rechazo (tolera mayúsculas, espacios y punto final).

    Una respuesta parcial que contenga la frase en el medio, o algo parecido, no es rechazo.

    Args:
        text: respuesta del LLM.

    Returns:
        Si es una abstención.
    """
    return _normalize(text) == _normalize(REFUSAL_PHRASE)


def _drop_citations(text: str, invalid: set[str]) -> str:
    """Quita del texto los ids inválidos; un corchete que queda vacío se elimina entero."""

    def fix(match: re.Match) -> str:
        parts = [p.strip() for p in match.group(1).split(",")]
        if not any(_ID.match(p) for p in parts):
            return match.group(0)  # no es una cita: se deja como está
        keep = [p for p in parts if p not in invalid]
        return f"[{', '.join(keep)}]" if keep else ""

    cleaned = _BRACKET.sub(fix, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # "días ." -> "días."
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def generate_answer(question: str, chunks: list, llm, prompt: dict | None = None) -> dict:
    """Genera la respuesta con el contrato de Nubbix Assist.

    Args:
        question: pregunta del usuario.
        chunks: RetrievedChunk recuperados, en orden de score.
        llm: objeto con .generate(system, user) -> str.
        prompt: prompt de generación ya cargado (por defecto, prompts/generation.yaml).

    Returns:
        {user_question, system_answer, chunks_related:[{chunk_id, source, section, content, score}],
         meta:{prompt_version, refusal, invalid_citations, uncited, retrieved}}.
        chunks_related trae sólo los chunks citados, en orden de cita; vacío en un rechazo.
    """
    prompt = prompt or load_prompt("generation")
    meta = {
        "prompt_version": prompt["version"],
        "refusal": False,
        "invalid_citations": [],
        "uncited": False,
        "retrieved": [c.chunk_id for c in chunks],
    }
    if not chunks:  # nada que darle al LLM: abstención sin gastar una llamada
        meta["refusal"] = True
        return {"user_question": question, "system_answer": REFUSAL_PHRASE, "chunks_related": [], "meta": meta}

    raw = llm.generate(prompt["system"], render(prompt["user_template"], question=question, context=format_context(chunks)))
    by_id = {c.chunk_id: c for c in chunks}

    if is_refusal(raw):
        meta["refusal"] = True
        return {"user_question": question, "system_answer": REFUSAL_PHRASE, "chunks_related": [], "meta": meta}

    cited = extract_citations(raw)
    invalid = [cid for cid in cited if cid not in by_id]
    answer = _drop_citations(raw, set(invalid)) if invalid else raw.strip()
    valid = [cid for cid in cited if cid in by_id]
    meta["invalid_citations"] = invalid
    meta["uncited"] = not valid  # respuesta con datos pero sin ninguna cita válida: sospechosa
    related = [
        {"chunk_id": cid, "source": by_id[cid].source, "section": by_id[cid].section,
         "content": by_id[cid].content, "score": by_id[cid].score}
        for cid in valid
    ]
    return {"user_question": question, "system_answer": answer, "chunks_related": related, "meta": meta}
