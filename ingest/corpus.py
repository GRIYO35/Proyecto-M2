"""Carga del corpus: los .md de data/corpus/ tal cual, con título y hash de contenido."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_H1 = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    """Un documento del corpus.

    Attributes:
        source: nombre del archivo (p. ej. "hr_policies.md"); es el prefijo de los chunk_id.
        title: texto del H1 del archivo (o el nombre del archivo si no tiene H1).
        text: contenido completo con saltos de línea normalizados a "\\n".
        doc_hash: sha256 del texto; se guarda en cada chunk para detectar un índice desactualizado.
    """

    source: str
    title: str
    text: str
    doc_hash: str


def load_document(path: Path) -> Document:
    """Lee un .md y arma su `Document`.

    Args:
        path: ruta al archivo markdown.

    Returns:
        El documento, con CRLF normalizado a LF (así el hash no depende del sistema operativo).
    """
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = _H1.search(text)
    title = match.group(1) if match else path.stem
    doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Document(source=path.name, title=title, text=text, doc_hash=doc_hash)


def load_corpus(corpus_dir: Path | str) -> list[Document]:
    """Carga todos los .md de `corpus_dir`, ordenados por nombre (resultado determinista).

    Args:
        corpus_dir: carpeta del corpus.

    Returns:
        Un `Document` por archivo.

    Raises:
        FileNotFoundError: si la carpeta no existe o no tiene ningún .md.
    """
    corpus_dir = Path(corpus_dir)
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No hay archivos .md en {corpus_dir}")
    return [load_document(p) for p in paths]
