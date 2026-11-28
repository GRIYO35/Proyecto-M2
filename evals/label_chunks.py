"""Completa `chunks_esperados` del golden dataset a partir de la evidencia textual.

Un chunk es esperado para una pregunta si contiene completa alguna alternativa de alguna
pieza de evidencia (misma regla que `evals.metrics.covers`). Reescribe el jsonl (idempotente)
e imprime un reporte para revisar el etiquetado.

Uso:
    python -m evals.label_chunks [--dataset evals/dataset.jsonl] [--revision docs/revision_dataset.md]

Volver a correrlo si cambian los parámetros de chunking.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from evals.metrics import covers, normalize
from ingest.chunking import STRATEGIES, chunk_corpus
from ingest.corpus import load_corpus
from src.config import CORPUS_DIR, ROOT

DEFAULT_DATASET = ROOT / "evals" / "dataset.jsonl"


def load(path: Path) -> list[dict]:
    """Lee un jsonl (una pregunta por línea)."""
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def save(path: Path, rows: list[dict]) -> None:
    """Escribe el jsonl con UTF-8 legible y orden de claves estable."""
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def label(rows: list[dict], chunks_by_strategy: dict[str, list]) -> list[dict]:
    """Calcula chunks_esperados para cada pregunta y estrategia.

    Args:
        rows: preguntas del dataset.
        chunks_by_strategy: {estrategia: [Chunk]}.

    Returns:
        Las mismas preguntas con `chunks_esperados` recalculado (ids en orden de documento).
    """
    for r in rows:
        r["chunks_esperados"] = {
            s: [c.chunk_id for c in chunks if any(covers(c.content, p) for p in r["evidencia"])]
            for s, chunks in chunks_by_strategy.items()
        }
    return rows


def report(rows: list[dict], chunks_by_strategy: dict[str, list], corpus_text: str) -> dict:
    """Diagnóstico del etiquetado.

    Returns:
        dict con: no_unicas (pieza con alguna alternativa que aparece más de una vez en el corpus),
        no_encontradas, multi_structure (pieza en más de un chunk de structure), partidas_fixed
        (pieza que ningún chunk fixed contiene completa) y conteo por tipo.
    """
    out = {"no_unicas": [], "no_encontradas": [], "multi_structure": [], "partidas_fixed": []}
    for r in rows:
        for p in r["evidencia"]:
            label_p = " | ".join(p)
            counts = [corpus_text.count(normalize(a)) for a in p]
            if any(c == 0 for c in counts):
                out["no_encontradas"].append((r["id"], label_p))
            if any(c > 1 for c in counts):
                out["no_unicas"].append((r["id"], label_p, max(counts)))
            holders = [c.chunk_id for c in chunks_by_strategy["structure"] if covers(c.content, p)]
            if len(holders) > 1:
                out["multi_structure"].append((r["id"], label_p, holders))
            if not any(covers(c.content, p) for c in chunks_by_strategy["fixed"]):
                out["partidas_fixed"].append((r["id"], label_p))
    out["por_tipo"] = dict(Counter(r["tipo"] for r in rows))
    return out


def format_report(rep: dict) -> str:
    """El reporte como texto markdown."""
    lines = ["Conteo por tipo: " + ", ".join(f"{k}={v}" for k, v in sorted(rep["por_tipo"].items()))]
    sections = [
        ("Piezas NO encontradas en el corpus", rep["no_encontradas"], lambda x: f"{x[0]}: {x[1]}"),
        ("Piezas NO únicas en el corpus (aparecen más de una vez)", rep["no_unicas"], lambda x: f"{x[0]}: {x[1]} (x{x[2]})"),
        ("Piezas en más de un chunk de structure", rep["multi_structure"], lambda x: f"{x[0]}: {x[1]} -> {', '.join(x[2])}"),
        ("Piezas partidas en fixed (ningún chunk las contiene completas)", rep["partidas_fixed"], lambda x: f"{x[0]}: {x[1]}"),
    ]
    for title, items, fmt in sections:
        lines.append(f"\n{title}: {len(items)}")
        lines += [f"- {fmt(x)}" for x in items]
    return "\n".join(lines)


def _cell(text: str) -> str:
    """Escapa un texto para una celda de tabla markdown."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def revision_table(rows: list[dict]) -> str:
    """Tabla para la revisión humana del dataset (una fila por pregunta)."""
    head = ("| id | origen | tipo | pregunta | evidencia (piezas) | hechos_clave | hard_negative | "
            "respuesta_referencia | chunks structure | chunks fixed | OK/corrección (Marcos) |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    body = []
    for r in rows:
        ev = "<br>".join(f"{i}. «{' / '.join(_cell(a) for a in p)}»" for i, p in enumerate(r["evidencia"], 1)) or "—"
        body.append("| " + " | ".join([
            r["id"], r.get("origen", ""), r["tipo"], _cell(r["pregunta"]), ev,
            _cell(", ".join(r["hechos_clave"])) or "—", _cell(r["hard_negative"] or "—"),
            _cell(r["respuesta_referencia"]), ", ".join(r["chunks_esperados"]["structure"]) or "—",
            ", ".join(r["chunks_esperados"]["fixed"]) or "—", " ",
        ]) + " |")
    return head + "\n" + "\n".join(body)


def main(argv: list[str] | None = None) -> int:
    """CLI del etiquetador.

    Returns:
        0 si toda la evidencia existe en el corpus; 1 si alguna pieza no se encontró.
    """
    parser = argparse.ArgumentParser(description="Completa chunks_esperados desde la evidencia.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--revision", type=Path, default=None, help="escribe además la tabla de revisión (markdown)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    docs = load_corpus(CORPUS_DIR)
    chunks = {s: chunk_corpus(docs, s) for s in STRATEGIES}
    corpus_text = "\n".join(normalize(d.text) for d in docs)
    rows = label(load(args.dataset), chunks)
    save(args.dataset, rows)
    rep = report(rows, chunks, corpus_text)
    text = format_report(rep)
    print(f"{len(rows)} preguntas etiquetadas -> {args.dataset}\n{text}")
    if args.revision:
        args.revision.parent.mkdir(parents=True, exist_ok=True)
        args.revision.write_text(
            "# Revisión del golden dataset\n\n"
            "Completar la última columna con OK o la corrección. La evidencia es el fragmento mínimo y único "
            "del corpus; `chunks_esperados` lo calcula `python -m evals.label_chunks` (no se edita a mano).\n\n"
            f"## Reporte del etiquetador\n\n{text}\n\n## Preguntas\n\n{revision_table(rows)}\n",
            encoding="utf-8",
        )
        print(f"Tabla de revisión -> {args.revision}")
    return 1 if rep["no_encontradas"] else 0


if __name__ == "__main__":
    sys.exit(main())
