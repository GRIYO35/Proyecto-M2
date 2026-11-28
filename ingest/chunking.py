"""Chunking del corpus con dos estrategias.

- `fixed`: ventanas de N tokens con solapamiento, cortadas a ciegas sobre el texto crudo.
  Es la línea de base: no sabe nada de la estructura del markdown.
- `structure`: un chunk por sección `##`, precedido por la ruta "Título > Sección" para
  que el chunk se entienda solo. Si una sección es muy larga se parte por bloques
  (párrafos) y, si un bloque solo se pasa, por líneas enteras. Nunca corta una línea.

Los chunk_id son `{source}_{n}`, con n correlativo por documento: deterministas, así el
golden dataset puede referirlos.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken

from ingest.corpus import Document
from src.config import STRATEGIES  # fuente única; se re-exporta acá

ENCODING = "cl100k_base"
DEFAULT_PARAMS: dict[str, dict[str, int]] = {
    "fixed": {"size": 120, "overlap": 30},
    "structure": {"max_tokens": 350},
}

_H2 = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class Chunk:
    """Un fragmento indexable.

    Attributes:
        chunk_id: "{source}_{n}", único por documento y estrategia.
        source: documento de origen.
        section: título del "##" vigente donde empieza el chunk.
        strategy: "fixed" o "structure".
        content: texto que se embebe, se busca y se cita.
        metadata: dict plano (sólo str/int/float/bool) para guardar en Chroma.
    """

    chunk_id: str
    source: str
    section: str
    strategy: str
    content: str
    metadata: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    """Tokenizador compartido (cargarlo es lento: se hace una vez)."""
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    """Cantidad de tokens de `text` con cl100k_base.

    Args:
        text: texto a medir.

    Returns:
        Número de tokens.
    """
    return len(_encoding().encode(text))


def _sections(doc: Document) -> list[tuple[int, str]]:
    """Posición (offset de carácter) y título de cada "##" del documento, en orden."""
    return [(m.start(), m.group(1)) for m in _H2.finditer(doc.text)]


def _section_at(sections: list[tuple[int, str]], offset: int) -> str:
    """Título del "##" vigente en `offset`; antes del primero, el primero del documento."""
    current = sections[0][1] if sections else ""
    for start, title in sections:
        if start > offset:
            break
        current = title
    return current


def _make_chunk(doc: Document, strategy: str, index: int, section: str, content: str, **extra) -> Chunk:
    """Arma un `Chunk` con id y metadata plana."""
    metadata = {
        "source": doc.source,
        "title": doc.title,
        "section": section,
        "strategy": strategy,
        "doc_hash": doc.doc_hash,
        "chunk_index": index,
        "n_tokens": count_tokens(content),
        **extra,
    }
    return Chunk(f"{doc.source}_{index}", doc.source, section, strategy, content, metadata)


def _token_char_offsets(text: str) -> list[int]:
    """Offset de carácter donde empieza cada token de `text`, más uno final = len(text).

    Un token puede empezar a mitad de un carácter multibyte (tildes, ñ): en ese caso se
    redondea hacia atrás al inicio del carácter, para que los cortes nunca rompan UTF-8.
    """
    enc = _encoding()
    raw = text.encode("utf-8")
    offsets, byte_pos = [], 0
    for token in enc.encode(text):
        offsets.append(len(raw[:byte_pos].decode("utf-8", errors="ignore")))
        byte_pos += len(enc.decode_single_token_bytes(token))
    offsets.append(len(text))
    return offsets


def chunk_fixed(doc: Document, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Parte el documento en ventanas de `size` tokens que se solapan `overlap` tokens.

    El contenido es un slice crudo de `doc.text` (no se antepone ningún encabezado); la
    sección sólo va en la metadata. Con overlap=0 concatenar los chunks reproduce el texto.

    Args:
        doc: documento a partir.
        size: tokens por ventana.
        overlap: tokens que se repiten entre ventanas consecutivas.

    Returns:
        Chunks en orden de aparición.

    Raises:
        ValueError: si size < 1, overlap < 0 u overlap >= size.
    """
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError(f"Parámetros inválidos: size={size}, overlap={overlap} (se requiere 0 <= overlap < size)")
    offsets = _token_char_offsets(doc.text)
    n_tokens = len(offsets) - 1
    sections = _sections(doc)
    chunks: list[Chunk] = []
    step = size - overlap
    for start in range(0, n_tokens, step):
        end = min(start + size, n_tokens)
        content = doc.text[offsets[start]:offsets[end]]
        if content.strip():
            section = _section_at(sections, offsets[start])
            chunks.append(_make_chunk(doc, "fixed", len(chunks), section, content, size=size, overlap=overlap))
        if end == n_tokens:
            break
    return chunks


def _group(units: list[str], separator: str, header: str, max_tokens: int) -> list[str]:
    """Agrupa `units` en orden, sin pasarse de `max_tokens` (contando el encabezado).

    Una unidad que sola ya se pasa queda en un grupo propio: nunca se corta.
    """
    groups: list[list[str]] = []
    for unit in units:
        if groups and count_tokens(header + separator.join(groups[-1] + [unit])) <= max_tokens:
            groups[-1].append(unit)
        else:
            groups.append([unit])
    return [separator.join(g) for g in groups]


def _split_body(body: str, header: str, max_tokens: int) -> list[str]:
    """Parte el cuerpo de una sección: primero por bloques; un bloque grande, por líneas."""
    if count_tokens(header + body) <= max_tokens:
        return [body]
    pieces: list[str] = []
    for block in _group([b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()], "\n\n", header, max_tokens):
        if count_tokens(header + block) <= max_tokens:
            pieces.append(block)
        else:
            lines = [l for l in block.splitlines() if l.strip()]
            pieces.extend(_group(lines, "\n", header, max_tokens))
    return pieces


def chunk_by_structure(doc: Document, max_tokens: int = 350) -> list[Chunk]:
    """Un chunk por sección "##", con la ruta "Título > Sección" como primera línea.

    El H1 no genera chunk propio (es el título). Si una sección supera `max_tokens`, se
    parte en sub-chunks que repiten el encabezado.

    Args:
        doc: documento a partir.
        max_tokens: tope por chunk, encabezado incluido (salvo una línea que sola lo supere).

    Returns:
        Chunks en orden de aparición.

    Raises:
        ValueError: si max_tokens < 1.
    """
    if max_tokens < 1:
        raise ValueError(f"max_tokens tiene que ser >= 1: {max_tokens}")
    sections = _sections(doc)
    chunks: list[Chunk] = []
    for i, (start, title) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else len(doc.text)
        body = doc.text[start:end].split("\n", 1)[1].strip() if "\n" in doc.text[start:end] else ""
        if not body:
            continue
        header = f"{doc.title} > {title}\n\n"
        for piece in _split_body(body, header, max_tokens):
            chunks.append(_make_chunk(doc, "structure", len(chunks), title, header + piece, max_tokens=max_tokens))
    return chunks


def chunk_corpus(docs: list[Document], strategy: str, **params) -> list[Chunk]:
    """Chunkea todo el corpus con una estrategia.

    Args:
        docs: documentos de `load_corpus`.
        strategy: "fixed" o "structure".
        **params: sobrescriben los de `DEFAULT_PARAMS[strategy]` (size/overlap o max_tokens).

    Returns:
        Todos los chunks, documento por documento.

    Raises:
        ValueError: si la estrategia no existe.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Estrategia desconocida {strategy!r}; opciones: {', '.join(STRATEGIES)}")
    merged = {**DEFAULT_PARAMS[strategy], **params}
    fn = chunk_fixed if strategy == "fixed" else chunk_by_structure
    return [c for doc in docs for c in fn(doc, **merged)]
