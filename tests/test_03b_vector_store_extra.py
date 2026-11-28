"""Fase 3 · Tests propios: VectorStore.query blindado contra resultados raros de Chroma y ef_search fijo."""
import logging

import pytest

from conftest import STRATEGIES


class ColeccionFalsa:
    """Imita una colección de Chroma que devuelve lo que le digamos."""

    metadata = {"embedding_dim": 3}

    def __init__(self, ids, distances, total=5):
        self._ids, self._distances, self._total = ids, distances, total

    def count(self):
        return self._total

    def query(self, **kwargs):
        return {"ids": [self._ids], "distances": [self._distances]}


@pytest.fixture
def store(tmp_path):
    from src.vector_store import VectorStore
    return VectorStore(tmp_path, "structure")


def test_desordenado_y_duplicado_se_ordena_deduplica_y_avisa(store, monkeypatch, caplog):
    col = ColeccionFalsa(ids=["b", "a", "b", "c"], distances=[0.4, 0.1, 0.2, 0.3])
    monkeypatch.setattr(store, "_collection", lambda: col)
    with caplog.at_level(logging.WARNING, logger="vector_store"):
        res = store.query([0.0, 0.0, 1.0], 4)
    assert [c for c, _ in res] == ["a", "b", "c"]                       # únicos, por similitud
    assert res[1][1] == pytest.approx(0.8)                              # "b" se queda con su mejor similitud
    assert [s for _, s in res] == sorted([s for _, s in res], reverse=True)
    msg = caplog.text
    assert "duplicados" in msg and "desordenado" in msg and "nubbix_structure" in msg
    assert "pedidos=4" in msg and "recibidos=4" in msg and "'b', 'a', 'b', 'c'" in msg


def test_incompleto_avisa(store, monkeypatch, caplog):
    monkeypatch.setattr(store, "_collection", lambda: ColeccionFalsa(ids=["a"], distances=[0.1]))
    with caplog.at_level(logging.WARNING, logger="vector_store"):
        assert store.query([0.0, 0.0, 1.0], 3) == [("a", pytest.approx(0.9))]
    assert "incompleto" in caplog.text and "pedidos=3 recibidos=1" in caplog.text


def test_resultado_normal_no_avisa(store, monkeypatch, caplog):
    monkeypatch.setattr(store, "_collection", lambda: ColeccionFalsa(ids=["a", "b"], distances=[0.1, 0.2]))
    with caplog.at_level(logging.WARNING, logger="vector_store"):
        store.query([0.0, 0.0, 1.0], 2)
    assert caplog.text == ""


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ef_search_fijo_en_la_coleccion(built_index, strategy):
    from src.vector_store import EF_SEARCH, VectorStore
    assert VectorStore(built_index["persist_dir"], strategy).info()["ef_search"] == EF_SEARCH


def test_embedder_openai_reintenta_errores_de_conexion(monkeypatch):
    """Sin red: el cliente simulado falla 2 veces con 'Connection error' y después responde."""
    import types

    import httpx
    import openai

    import src.llm as llm_mod
    from src.embeddings import OpenAIEmbedder

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    import src.embeddings as emb_mod
    monkeypatch.setattr(emb_mod.time, "sleep", lambda s: None)

    class Embeddings:
        intentos = 0

        def create(self, model, input):
            Embeddings.intentos += 1
            if Embeddings.intentos <= 2:
                raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))
            data = [types.SimpleNamespace(index=i, embedding=[float(i)]) for i in reversed(range(len(input)))]
            return types.SimpleNamespace(data=data, usage=types.SimpleNamespace(prompt_tokens=7))

    e = OpenAIEmbedder()
    e._client = types.SimpleNamespace(embeddings=Embeddings())
    assert e.embed(["a", "b"]) == [[0.0], [1.0]]          # ordenado por index
    assert Embeddings.intentos == 3 and e.tokens_used == 7
