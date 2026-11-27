"""Fase 2 · Chunking: dos estrategias realmente distintas, con metadatos e ids deterministas.

Contrato (ingest/chunking.py):
    STRATEGIES = ("fixed", "structure")
    Chunk: dataclass con chunk_id, source, section, strategy, content, metadata (dict plano)
    chunk_fixed(doc, size=..., overlap=...) -> list[Chunk]       # tamaño fijo en TOKENS (tiktoken cl100k_base) con overlap.
                                                                 # Es la estrategia "ciega": content = slice crudo de doc.text,
                                                                 # sin anteponer encabezados (la sección va sólo en metadata).
    chunk_by_structure(doc, max_tokens=...) -> list[Chunk]       # un chunk por sección "##". Si la sección supera max_tokens
                                                                 # se parte agrupando bloques (separados por línea en blanco);
                                                                 # si un bloque solo se pasa, se agrupan LÍNEAS enteras
                                                                 # (oración o ítem de lista). Nunca se corta una línea.
                                                                 # Primera línea de cada chunk = ruta "Título doc > Sección";
                                                                 # luego línea en blanco y el cuerpo.
    chunk_corpus(docs, strategy, **params) -> list[Chunk]       # params por defecto: fixed 120/30, structure 350
    section = título del "##" vigente donde EMPIEZA el chunk; si empieza antes del primer "##" (en el H1),
              se usa el primer "##" del documento. El H1 es el título del doc: no genera un chunk propio en structure.
    count_tokens(text) -> int
    chunk_id = f"{source}_{indice}"  (índice 0..n-1 por documento y estrategia, ej. "hr_policies.md_3")
"""
import re

import pytest

from conftest import STRATEGIES, normalize


def test_estrategias_declaradas():
    from ingest.chunking import STRATEGIES as declared
    assert tuple(declared) == STRATEGIES


def test_al_menos_una_estrategia_tiene_20_chunks_o_mas(chunks_by_strategy):
    counts = {s: len(c) for s, c in chunks_by_strategy.items()}
    assert max(counts.values()) >= 20, f"La consigna pide >=20 chunks en al menos una estrategia: {counts}"


def test_las_dos_estrategias_producen_cortes_distintos(chunks_by_strategy):
    a = [c.content for c in chunks_by_strategy["fixed"]]
    b = [c.content for c in chunks_by_strategy["structure"]]
    assert a != b


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_metadatos_minimos(chunks_by_strategy, strategy):
    for c in chunks_by_strategy[strategy]:
        assert c.strategy == strategy
        assert c.source in {"hr_policies.md", "it_manual.md", "finance_processes.md"}
        assert c.section, f"{c.chunk_id} no tiene sección"
        assert c.content.strip()
        for key in ("source", "section", "strategy", "doc_hash"):
            assert key in c.metadata, f"falta metadata '{key}' en {c.chunk_id}"
        # Chroma sólo acepta metadatos planos
        assert all(isinstance(v, (str, int, float, bool)) for v in c.metadata.values())


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ids_unicos_y_con_formato(chunks_by_strategy, strategy):
    ids = [c.chunk_id for c in chunks_by_strategy[strategy]]
    assert len(ids) == len(set(ids))
    for c in chunks_by_strategy[strategy]:
        assert re.fullmatch(r"[a-z_]+\.md_\d+", c.chunk_id), c.chunk_id
        assert c.chunk_id.startswith(c.source + "_")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ids_deterministas(corpus_docs, chunks_by_strategy, strategy):
    from ingest.chunking import chunk_corpus
    again = chunk_corpus(corpus_docs, strategy)
    assert [(c.chunk_id, c.content) for c in again] == [
        (c.chunk_id, c.content) for c in chunks_by_strategy[strategy]
    ]


# ---------------------------------------------------------------- fixed
def test_fixed_respeta_tamanio_en_tokens(corpus_docs):
    from ingest.chunking import chunk_fixed, count_tokens
    for doc in corpus_docs:
        for c in chunk_fixed(doc, size=100, overlap=20):
            # +2 de tolerancia por re-tokenizar un corte hecho por offsets de caracteres
            assert count_tokens(c.content) <= 102, (c.chunk_id, count_tokens(c.content))


def test_fixed_tiene_overlap_entre_chunks_consecutivos(corpus_docs):
    from ingest.chunking import chunk_fixed
    doc = next(d for d in corpus_docs if d.source == "hr_policies.md")
    chunks = chunk_fixed(doc, size=100, overlap=20)
    assert len(chunks) >= 3
    for prev, nxt in zip(chunks, chunks[1:]):
        tail = prev.content[-20:]
        assert tail in nxt.content, "el final de un chunk tiene que repetirse al inicio del siguiente"


def test_fixed_sin_overlap_no_repite(corpus_docs):
    from ingest.chunking import chunk_fixed
    doc = next(d for d in corpus_docs if d.source == "it_manual.md")
    chunks = chunk_fixed(doc, size=100, overlap=0)
    assert "".join(c.content for c in chunks).replace("\r\n", "\n") == doc.text.replace("\r\n", "\n")


def test_fixed_valida_parametros(corpus_docs):
    from ingest.chunking import chunk_fixed
    with pytest.raises(ValueError):
        chunk_fixed(corpus_docs[0], size=100, overlap=100)


def test_fixed_metadata_seccion_es_la_del_inicio_del_chunk(chunks_by_strategy):
    first = next(c for c in chunks_by_strategy["fixed"] if c.chunk_id == "hr_policies.md_0")
    assert "Licencias y Vacaciones" in first.section


# ---------------------------------------------------------------- structure
def test_structure_un_chunk_por_seccion_cuando_entra(chunks_by_strategy):
    sections = {(c.source, c.section) for c in chunks_by_strategy["structure"]}
    # cada documento tiene 6 secciones "##"
    for src in ("hr_policies.md", "it_manual.md", "finance_processes.md"):
        assert len({s for (d, s) in sections if d == src}) == 6, src


def test_structure_antepone_ruta_de_headers(chunks_by_strategy):
    c = next(c for c in chunks_by_strategy["structure"]
             if c.source == "hr_policies.md" and "Licencias y Vacaciones" in c.section)
    first_line = c.content.splitlines()[0]
    assert "Políticas de Recursos Humanos - Nubbix" in first_line
    assert "Licencias y Vacaciones" in first_line


def test_structure_no_parte_la_lista_de_licencias(chunks_by_strategy):
    """Distractor cercano: las 4 licencias especiales tienen que quedar en el MISMO chunk."""
    items = ["Nacimiento o adopción", "Matrimonio: 10 días corridos", "Fallecimiento de familiar directo", "Días por estudio"]
    holders = [c for c in chunks_by_strategy["structure"] if all(i in c.content for i in items)]
    assert len(holders) == 1


def test_structure_no_mezcla_secciones(chunks_by_strategy):
    for c in chunks_by_strategy["structure"]:
        headings = [l for l in c.content.splitlines() if l.startswith("## ")]
        assert len(headings) <= 1, f"{c.chunk_id} mezcla secciones: {headings}"


def test_structure_parte_por_bloques_si_supera_max_tokens(corpus_docs):
    from ingest.chunking import chunk_by_structure
    doc = next(d for d in corpus_docs if d.source == "hr_policies.md")
    small = chunk_by_structure(doc, max_tokens=40)
    normal = chunk_by_structure(doc, max_tokens=1000)
    assert len(small) > len(normal)
    # ninguna línea (oración o ítem de lista) queda partida por la mitad
    doc_lines = {l.strip() for l in doc.text.splitlines()}
    for c in small:
        for line in c.content.splitlines()[1:]:
            if line.strip():
                assert line.strip() in doc_lines, f"línea cortada: {line!r}"
    # y cada sub-chunk repite su encabezado
    for c in small:
        assert c.content.splitlines()[0].startswith("Políticas de Recursos Humanos - Nubbix")


def test_structure_cubre_todo_el_texto(corpus_docs, chunks_by_strategy):
    """Ninguna oración del corpus se pierde al chunkear por estructura."""
    joined = normalize(" ".join(c.content for c in chunks_by_strategy["structure"]))
    for doc in corpus_docs:
        for line in doc.text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                assert normalize(line) in joined, line
