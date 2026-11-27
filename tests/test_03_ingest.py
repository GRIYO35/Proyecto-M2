"""Fase 3 · Ingesta e índice: Chroma persistente, una colección por estrategia, idempotente.

Contrato:
    src/embeddings.py   get_embedder(provider=None) -> Embedder  (provider por env EMBEDDING_PROVIDER: "openai" | "local" | "fake")
                        Embedder: .model_name, .dim, .embed(list[str]) -> list[list[float]]
    src/vector_store.py VectorStore(persist_dir, strategy)        # colección f"nubbix_{strategy}", espacio coseno,
                                                                  # embedding_function=None
                        .upsert(chunks, vectors, embedder) .query(vector, n) -> list[(chunk_id, similitud)]
                        .get_all() -> list[dict(chunk_id, content, metadata)]  .count() -> int
                        .info() -> dict(strategy, space, embedding_model, embedding_dim, count)
                        .exists() -> bool
    ingest/ingest.py    build_index(strategy, corpus_dir, persist_dir, embedder, reset=False) -> int (chunks indexados)
                        CLI: python -m ingest.ingest --strategy {fixed,structure,all} [--reset]
"""
import subprocess
import sys

import pytest

from conftest import CORPUS_DIR, ROOT, STRATEGIES, FakeEmbedder


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_indice_tiene_todos_los_chunks(built_index, chunks_by_strategy, strategy):
    from src.vector_store import VectorStore
    store = VectorStore(built_index["persist_dir"], strategy)
    assert store.count() == len(chunks_by_strategy[strategy])
    ids = {r["chunk_id"] for r in store.get_all()}
    assert ids == {c.chunk_id for c in chunks_by_strategy[strategy]}


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_info_registra_modelo_dimension_y_metrica(built_index, strategy):
    from src.vector_store import VectorStore
    info = VectorStore(built_index["persist_dir"], strategy).info()
    assert info["strategy"] == strategy
    assert info["space"] == "cosine"
    assert info["embedding_model"] == FakeEmbedder.model_name
    assert info["embedding_dim"] == 256


def test_metadatos_quedan_en_el_indice(built_index):
    from src.vector_store import VectorStore
    rec = next(r for r in VectorStore(built_index["persist_dir"], "structure").get_all()
               if r["chunk_id"] == "it_manual.md_0")
    assert rec["metadata"]["source"] == "it_manual.md"
    assert rec["metadata"]["strategy"] == "structure"
    assert rec["metadata"]["section"]
    assert "GitHub" in rec["content"]


def test_query_devuelve_similitud_no_distancia(built_index):
    from src.vector_store import VectorStore
    store = VectorStore(built_index["persist_dir"], "structure")
    rec = next(r for r in store.get_all() if r["chunk_id"] == "hr_policies.md_0")
    vec = FakeEmbedder().embed([rec["content"]])[0]
    results = store.query(vec, 3)
    assert results[0][0] == "hr_policies.md_0"
    assert results[0][1] == pytest.approx(1.0, abs=1e-3)       # mismo texto -> similitud ~1
    assert results[0][1] >= results[1][1] >= results[2][1]


def test_reindexar_es_idempotente(tmp_path):
    from ingest.ingest import build_index
    from src.vector_store import VectorStore
    emb = FakeEmbedder()
    n1 = build_index("structure", CORPUS_DIR, tmp_path, emb)
    n2 = build_index("structure", CORPUS_DIR, tmp_path, emb)
    assert n1 == n2 == VectorStore(tmp_path, "structure").count()   # upsert, sin duplicados


def test_colecciones_separadas_por_estrategia(built_index, chunks_by_strategy):
    from src.vector_store import VectorStore
    a = VectorStore(built_index["persist_dir"], "fixed").count()
    b = VectorStore(built_index["persist_dir"], "structure").count()
    assert (a, b) == (len(chunks_by_strategy["fixed"]), len(chunks_by_strategy["structure"]))


def test_embeddings_en_lote(tmp_path):
    """Se embebe en lotes, no una llamada por chunk."""
    from ingest.ingest import build_index
    emb = FakeEmbedder()
    n = build_index("fixed", CORPUS_DIR, tmp_path, emb)
    assert emb.texts_seen == n
    assert emb.calls < n


def test_get_embedder_fake_por_env(monkeypatch):
    from src.embeddings import get_embedder
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    e = get_embedder()
    v = e.embed(["hola mundo", "hola mundo"])
    assert len(v) == 2 and len(v[0]) == e.dim
    assert v[0] == v[1]                                     # determinista


def test_cli_ingesta_de_cero(fake_env):
    r = subprocess.run([sys.executable, "-m", "ingest.ingest", "--strategy", "all", "--reset"],
                       cwd=ROOT, env=fake_env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    from src.vector_store import VectorStore
    for s in STRATEGIES:
        assert VectorStore(fake_env["CHROMA_DIR"], s).count() > 0


def test_cli_rechaza_estrategia_invalida(fake_env):
    r = subprocess.run([sys.executable, "-m", "ingest.ingest", "--strategy", "magia"],
                       cwd=ROOT, env=fake_env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode != 0
