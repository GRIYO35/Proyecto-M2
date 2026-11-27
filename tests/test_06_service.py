"""Fase 6 · Servicio de consulta: CLI que devuelve JSON, sin re-indexar.

Contrato:
    src/llm.py      get_llm(provider=None) -> LLM con .generate(system, user) -> str
                    providers por env LLM_PROVIDER: "openai" | "anthropic" | "fake"
                    "fake" cita el primer chunk del contexto (o devuelve REFUSAL_PHRASE si no hay contexto)
    src/service.py  IndexNotFoundError(Exception)
                    answer_question(question, strategy=None, top_k=None, *, persist_dir=None,
                                    embedder=None, llm=None, mode="hybrid") -> dict (contrato JSON)
                    Defaults desde env/config: STRATEGY (la elegida en el README), TOP_K, CHROMA_DIR.
    src/main.py     python -m src.main "pregunta" [--strategy] [--top-k] [--mode]
                    stdout = SÓLO el JSON (logs a stderr). Exit code != 0 si falta el índice.
"""
import json
import re
import subprocess
import sys

import pytest

from conftest import ROOT, FakeLLM, cite_first_chunk


def test_answer_question_end_to_end(built_index):
    from src.service import answer_question
    from src.vector_store import VectorStore
    before = VectorStore(built_index["persist_dir"], "structure").count()
    out = answer_question("¿Cuántos días me dan por casamiento?", strategy="structure", top_k=4,
                          persist_dir=built_index["persist_dir"], embedder=built_index["embedder"],
                          llm=FakeLLM(cite_first_chunk))
    assert set(out) >= {"user_question", "system_answer", "chunks_related"}
    assert len(out["chunks_related"]) == 1
    all_ids = {r["chunk_id"] for r in VectorStore(built_index["persist_dir"], "structure").get_all()}
    assert out["chunks_related"][0]["chunk_id"] in all_ids              # cita a un chunk REAL del índice
    assert VectorStore(built_index["persist_dir"], "structure").count() == before


def test_consultar_no_llama_a_la_ingesta(built_index, monkeypatch):
    import ingest.ingest as ing
    from src.service import answer_question

    def boom(*a, **k):
        raise AssertionError("la consulta NO debe re-indexar")
    monkeypatch.setattr(ing, "build_index", boom)
    answer_question("vacaciones", strategy="structure", persist_dir=built_index["persist_dir"],
                    embedder=built_index["embedder"], llm=FakeLLM(cite_first_chunk))


def test_indice_inexistente_da_error_claro(tmp_path):
    from src.service import IndexNotFoundError, answer_question
    from conftest import FakeEmbedder
    with pytest.raises(IndexNotFoundError, match=r"ingest"):
        answer_question("hola", strategy="structure", persist_dir=tmp_path / "vacio",
                        embedder=FakeEmbedder(), llm=FakeLLM("x"))


def test_get_llm_fake(monkeypatch):
    from src.llm import get_llm
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    out = get_llm().generate("sys", "Contexto:\n[it_manual.md_2] texto\nPregunta: x")
    assert "[it_manual.md_2]" in out


def test_cli_devuelve_json_valido(fake_env):
    ing = subprocess.run([sys.executable, "-m", "ingest.ingest", "--strategy", "structure", "--reset"],
                         cwd=ROOT, env=fake_env, capture_output=True, text=True, encoding="utf-8")
    assert ing.returncode == 0, ing.stderr
    r = subprocess.run([sys.executable, "-m", "src.main", "¿Con cuánta anticipación pido vacaciones?",
                        "--strategy", "structure"],
                       cwd=ROOT, env=fake_env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)                                   # stdout es SÓLO el JSON
    assert out["user_question"].startswith("¿Con cuánta")
    assert out["chunks_related"] and re.fullmatch(r"[a-z_]+\.md_\d+", out["chunks_related"][0]["chunk_id"])


def test_cli_sin_indice_falla_con_mensaje(fake_env):
    r = subprocess.run([sys.executable, "-m", "src.main", "hola", "--strategy", "structure"],
                       cwd=ROOT, env=fake_env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode != 0
    assert "ingest" in r.stderr.lower()


# ---------------------------------------------------------------- integración real
@pytest.mark.integration
def test_consulta_real_con_api():
    """Requiere índice real construido (python -m ingest.ingest --strategy all) y API keys en .env."""
    from src.service import answer_question
    out = answer_question("¿Hasta qué día del mes puedo cargar una rendición de gastos?")
    assert "25" in out["system_answer"]
    assert any(c["source"] == "finance_processes.md" for c in out["chunks_related"])


@pytest.mark.integration
def test_rechazo_real_con_api():
    from src.generation import is_refusal
    from src.service import answer_question
    out = answer_question("¿Nubbix tiene estacionamiento para empleados en la oficina?")
    assert is_refusal(out["system_answer"]) and out["chunks_related"] == []
