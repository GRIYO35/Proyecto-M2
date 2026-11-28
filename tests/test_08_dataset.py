"""Fase 8 · Golden dataset (evals/dataset.jsonl): estructura, cobertura de tipos y etiquetas verificadas.

Formato de cada línea:
{
  "id": "G-01",
  "tipo": "directa" | "sinonimo" | "termino_exacto" | "cruza_documentos" | "distractor" | "parcial" | "fuera_de_alcance",
  "pregunta": "...",
  "evidencia": [["texto copiado del corpus", "alternativa"], ...],   # [] si fuera_de_alcance
  "respuesta_referencia": "...",
  "hechos_clave": ["$45,000", ...],
  "hard_negative": "... | null",
  "fuera_de_alcance": false,
  "chunks_esperados": {"fixed": ["hr_policies.md_3", ...], "structure": [...]}
}
`chunks_esperados` se COMPLETA con `python -m evals.label_chunks` a partir de la evidencia
(un chunk es esperado si contiene completa alguna alternativa de alguna pieza).
Si cambiás parámetros de chunking, volvé a correr el etiquetador.

"parcial": la documentación responde sólo una parte. Tiene evidencia de la parte que sí está,
fuera_de_alcance=false, y hard_negative describe lo que falta o lo que confunde. Si el sistema
la rechaza, el runner lo cuenta como rechazo indebido.
"""
from collections import Counter

import pytest

from conftest import DATASET_PATH, STRATEGIES, load_dataset, normalize

MIN_BY_TYPE = {"directa": 3, "sinonimo": 4, "termino_exacto": 3,
               "cruza_documentos": 3, "distractor": 3, "parcial": 2, "fuera_de_alcance": 3}
REQUIRED = {"id", "tipo", "pregunta", "evidencia", "respuesta_referencia", "hechos_clave",
            "hard_negative", "fuera_de_alcance", "chunks_esperados"}


@pytest.fixture(scope="module")
def dataset():
    assert DATASET_PATH.exists(), "Falta evals/dataset.jsonl"
    return load_dataset()


@pytest.fixture(scope="module")
def corpus_norm(corpus_docs):
    return {d.source: normalize(d.text) for d in corpus_docs}


def _sources_of(piece, corpus_norm):
    return {src for src, txt in corpus_norm.items() if any(normalize(a) in txt for a in piece)}


def test_tamanio_minimo(dataset):
    assert len(dataset) >= 25


def test_campos_y_ids_unicos(dataset):
    for q in dataset:
        assert REQUIRED <= set(q), (q.get("id"), REQUIRED - set(q))
    assert len({q["id"] for q in dataset}) == len(dataset)
    assert len({normalize(q["pregunta"]) for q in dataset}) == len(dataset)


def test_cobertura_de_tipos(dataset):
    counts = Counter(q["tipo"] for q in dataset)
    assert set(counts) <= set(MIN_BY_TYPE), f"tipos desconocidos: {set(counts) - set(MIN_BY_TYPE)}"
    for tipo, minimo in MIN_BY_TYPE.items():
        assert counts[tipo] >= minimo, f"{tipo}: {counts[tipo]} < {minimo}"


def test_fuera_de_alcance_consistente(dataset):
    for q in dataset:
        if q["tipo"] == "fuera_de_alcance":
            assert q["fuera_de_alcance"] is True and q["evidencia"] == []
            assert all(v == [] for v in q["chunks_esperados"].values())
        else:
            assert q["fuera_de_alcance"] is False and q["evidencia"], q["id"]


def test_evidencia_existe_textual_en_el_corpus(dataset, corpus_norm):
    """Una evidencia que no existe da recall 0 aunque el retrieval sea perfecto."""
    for q in dataset:
        for piece in q["evidencia"]:
            assert isinstance(piece, list) and piece, q["id"]
            for alt in piece:
                assert _sources_of([alt], corpus_norm), f"{q['id']}: no está en el corpus -> {alt!r}"


def test_cruza_documentos_usa_dos_fuentes(dataset, corpus_norm):
    for q in dataset:
        if q["tipo"] == "cruza_documentos":
            srcs = set().union(*(_sources_of(p, corpus_norm) for p in q["evidencia"]))
            assert len(srcs) >= 2, f"{q['id']} no cruza documentos: {srcs}"


def test_distractor_documenta_hard_negative(dataset):
    for q in dataset:
        if q["tipo"] == "distractor":
            assert q["hard_negative"], q["id"]


def test_hechos_clave_estan_en_la_evidencia(dataset):
    for q in dataset:
        ev = " ".join(normalize(a) for p in q["evidencia"] for a in p)
        for f in q["hechos_clave"]:
            assert normalize(f) in ev, f"{q['id']}: hecho clave {f!r} no aparece en su evidencia"


def test_sinonimos_no_repiten_el_documento(dataset):
    """Una pregunta 'sinonimo' no puede contener textual ninguna evidencia (ni sus primeras 4 palabras)."""
    for q in dataset:
        if q["tipo"] == "sinonimo":
            pq = normalize(q["pregunta"])
            for p in q["evidencia"]:
                for alt in p:
                    head = " ".join(normalize(alt).split()[:4])
                    assert head not in pq, f"{q['id']} repite el documento: {head!r}"


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunks_esperados_coinciden_con_la_evidencia(dataset, chunks_by_strategy, strategy):
    chunks = chunks_by_strategy[strategy]
    for q in dataset:
        expected = {c.chunk_id for c in chunks
                    if any(normalize(a) in normalize(c.content) for p in q["evidencia"] for a in p)}
        assert set(q["chunks_esperados"][strategy]) == expected, (
            f"{q['id']} [{strategy}]: re-etiquetá con `python -m evals.label_chunks`")


def test_structure_cubre_toda_la_evidencia(dataset, chunks_by_strategy):
    """Con chunking por estructura ninguna pieza de evidencia puede quedar partida."""
    for q in dataset:
        for p in q["evidencia"]:
            assert any(any(normalize(a) in normalize(c.content) for a in p)
                       for c in chunks_by_strategy["structure"]), f"{q['id']}: pieza partida {p}"


def test_reporta_piezas_partidas_en_fixed(dataset, chunks_by_strategy, capsys):
    """Diagnóstico (no falla): cuántas piezas de evidencia quedaron partidas con tamaño fijo."""
    split = [(q["id"], p[0]) for q in dataset for p in q["evidencia"]
             if not any(any(normalize(a) in normalize(c.content) for a in p) for c in chunks_by_strategy["fixed"])]
    with capsys.disabled():
        print(f"\n[diagnóstico] piezas partidas en 'fixed': {len(split)}")
        for qid, txt in split:
            print(f"   {qid}: {txt[:70]}")
