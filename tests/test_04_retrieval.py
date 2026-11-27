"""Fase 4 · Retrieval: BM25 léxico, fusión RRF y retriever híbrido.

Contrato:
    src/lexical.py  tokenize(text) -> list[str]   # minúsculas, sin tildes, sin stopwords en español, split por no-alfanumérico
                    BM25Index(records)            # records: list[dict(chunk_id, content, ...)] (lo que da VectorStore.get_all())
                    .search(query, k) -> list[(chunk_id, score)]   (score > 0 solamente)
    src/hybrid.py   rrf(rankings: list[list[str]], k=60) -> list[(chunk_id, score)]  ordenado desc
                    RetrievedChunk: dataclass chunk_id, source, section, strategy, content, score
                    HybridRetriever(persist_dir, strategy, embedder, candidates=20)
                    .search(query, top_k, mode="hybrid") -> list[RetrievedChunk]   # mode: "hybrid" | "vector" | "lexical"
"""
import pytest

from conftest import STRATEGIES


# ---------------------------------------------------------------- tokenize / BM25
def test_tokenize_normaliza():
    from src.lexical import tokenize
    assert tokenize("Políticas de Contraseñas") == ["politicas", "contrasenas"]
    assert tokenize("Canal #people-avisos") == ["canal", "people", "avisos"]
    assert tokenize("USD 2000 y CISO") == ["usd", "2000", "ciso"]


def test_tokenize_no_borra_terminos_de_dominio():
    from src.lexical import tokenize
    for term in ["mfa", "vpn", "aws", "gcp", "cfo", "vp"]:
        assert term in tokenize(f"El {term.upper()} corporativo")


@pytest.fixture
def records(built_index):
    from src.vector_store import VectorStore
    return VectorStore(built_index["persist_dir"], "structure").get_all()


@pytest.mark.parametrize("query,expected_source,expected_in_content", [
    ("ExpenseHub", "finance_processes.md", "ExpenseHub"),
    ("#people-avisos", "hr_policies.md", "#people-avisos"),
    ("CISO", "it_manual.md", "CISO"),
    ("#nubbix-family", "hr_policies.md", "#nubbix-family"),
])
def test_bm25_encuentra_terminos_exactos(records, query, expected_source, expected_in_content):
    from src.lexical import BM25Index
    top_id, _ = BM25Index(records).search(query, 1)[0]
    top = next(r for r in records if r["chunk_id"] == top_id)
    assert top["metadata"]["source"] == expected_source
    assert expected_in_content in top["content"]


def test_bm25_sin_match_devuelve_vacio(records):
    from src.lexical import BM25Index
    assert BM25Index(records).search("zzzqqq inexistente", 5) == []


# ---------------------------------------------------------------- RRF
def test_rrf_formula_de_la_clase():
    from src.hybrid import rrf
    out = rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
    ids = [i for i, _ in out]
    assert ids == ["a", "c", "b", "d"]
    scores = dict(out)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["d"] == pytest.approx(1 / 63)


def test_rrf_premia_acuerdo():
    from src.hybrid import rrf
    out = dict(rrf([["x", "z", "y"], ["w", "v", "y"]]))
    assert out["y"] > out["x"]          # 3ro en ambos (2/63) le gana a 1ro en uno solo (1/61)


def test_rrf_listas_vacias():
    from src.hybrid import rrf
    assert rrf([[], []]) == []


# ---------------------------------------------------------------- HybridRetriever
@pytest.fixture
def retriever_factory(built_index):
    from src.hybrid import HybridRetriever

    def make(strategy="structure"):
        return HybridRetriever(built_index["persist_dir"], strategy, built_index["embedder"])
    return make


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("mode", ["hybrid", "vector", "lexical"])
def test_search_devuelve_top_k_retrievedchunks(retriever_factory, strategy, mode):
    res = retriever_factory(strategy).search("¿Cuántos días de vacaciones tengo?", top_k=4, mode=mode)
    assert 1 <= len(res) <= 4
    assert len({r.chunk_id for r in res}) == len(res)
    for r in res:
        assert r.strategy == strategy and r.source and r.content and isinstance(r.score, float)
    assert [r.score for r in res] == sorted([r.score for r in res], reverse=True)


def test_hibrida_rescata_termino_exacto(retriever_factory):
    res = retriever_factory().search("people-avisos", top_k=3, mode="hybrid")
    assert any("#people-avisos" in r.content for r in res)


def test_hibrida_es_union_de_ambos_rankings(retriever_factory):
    r = retriever_factory()
    q = "aprobación del CFO para compras grandes"
    hybrid = {c.chunk_id for c in r.search(q, top_k=20, mode="hybrid")}
    vector = {c.chunk_id for c in r.search(q, top_k=20, mode="vector")}
    lexical = {c.chunk_id for c in r.search(q, top_k=20, mode="lexical")}
    assert vector <= hybrid and lexical <= hybrid


def test_modo_invalido(retriever_factory):
    with pytest.raises(ValueError):
        retriever_factory().search("hola", top_k=3, mode="magia")


def test_consultar_no_reindexa(built_index, retriever_factory):
    """Buscar sólo embebe la pregunta: una llamada, un texto."""
    from src.hybrid import HybridRetriever
    from conftest import FakeEmbedder
    emb = FakeEmbedder()
    HybridRetriever(built_index["persist_dir"], "structure", emb).search("vacaciones", top_k=3)
    assert emb.calls == 1 and emb.texts_seen == 1
