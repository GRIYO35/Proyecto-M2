"""Fase 11 · Tests propios: la CLI sale con exit 4 y mensaje claro si se agotan los reintentos.

Caso real de la fase 11: en un clon limpio la red cortó la conexión con OpenAI al embeber la pregunta; la
excepción del SDK no estaba tipada y la CLI terminaba con traceback y exit 1 en lugar de exit 4.
Los clientes de OpenAI se simulan: siempre fallan con "Connection error" (sin red).
"""
import logging
import types

import httpx
import openai
import pytest


def _conexion_caida(*args, **kwargs):
    raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))


@pytest.fixture
def entorno(built_index, monkeypatch):
    import src.embeddings as emb_mod
    import src.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(emb_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("CHROMA_DIR", str(built_index["persist_dir"]))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return built_index


def _embedder_caido():
    from src.embeddings import OpenAIEmbedder
    e = OpenAIEmbedder()
    e.model_name, e.dim = "fake-hash-embedder", 256        # que coincida con el índice de prueba
    e._client = types.SimpleNamespace(embeddings=types.SimpleNamespace(create=_conexion_caida))
    return e


def _llm_caido():
    from src.llm import OpenAILLM
    llm = OpenAILLM()
    llm._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_conexion_caida)))
    return llm


def _correr(capsys, caplog):
    from src.main import main
    with caplog.at_level(logging.ERROR):
        rc = main(["¿Con cuánta anticipación pido vacaciones?", "--strategy", "structure"])
    return rc, capsys.readouterr().out, caplog.text


def test_embeddings_sin_red_exit_4(entorno, monkeypatch, capsys, caplog):
    import src.service as service
    from src.llm import FakeLLM
    monkeypatch.setattr(service, "get_embedder", _embedder_caido)
    monkeypatch.setattr(service, "get_llm", FakeLLM)
    rc, out, log = _correr(capsys, caplog)
    assert rc == 4 and out == ""                               # stdout sin JSON a medias
    assert "no se pudo contactar al proveedor openai (embeddings) después de 4 intentos" in log
    assert "Connection error" in log


def test_llm_sin_red_exit_4(entorno, monkeypatch, capsys, caplog):
    import src.service as service
    from src.embeddings import FakeEmbedder
    monkeypatch.setattr(service, "get_embedder", FakeEmbedder)
    monkeypatch.setattr(service, "get_llm", _llm_caido)
    rc, out, log = _correr(capsys, caplog)
    assert rc == 4 and out == ""
    assert "no se pudo contactar al proveedor openai después de 4 intentos" in log


def test_ingesta_sin_red_sale_con_error_claro(tmp_path, monkeypatch, caplog):
    import ingest.ingest as ing
    import src.embeddings as emb_mod
    monkeypatch.setattr(emb_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(ing, "get_embedder", _embedder_caido)
    with caplog.at_level(logging.ERROR):
        assert ing.main(["--strategy", "structure"]) == 1
    assert "no se pudo contactar al proveedor openai (embeddings)" in caplog.text
