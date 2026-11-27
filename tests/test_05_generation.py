"""Fase 5 · Generación con citas, prompts en YAML y rechazo honesto.

Contrato:
    prompts/generation.yaml           claves: version, system, user_template (con {question} y {context})
    prompts/judge_groundedness.yaml   claves: version, system, user_template (con {answer} y {context}) — SIN la respuesta de referencia
    src/generation.py
        REFUSAL_PHRASE: str                       # frase fija de abstención, también escrita en el prompt
        load_prompt(name) -> dict                 # lee prompts/{name}.yaml
        format_context(chunks) -> str             # cada chunk precedido por su id: "[hr_policies.md_0] ..."
        extract_citations(text) -> list[str]      # ids citados como [id] o [id1, id2], sin repetir, en orden
        is_refusal(text) -> bool
        generate_answer(question, chunks, llm) -> dict con el contrato
            {user_question, system_answer, chunks_related:[{chunk_id, source, section, content, score}]}
            chunks_related = SOLO los chunks recuperados que la respuesta cita (en orden de cita).
            Citas a ids que no estaban en el contexto se quitan del texto y no entran en chunks_related;
            se registran en out["meta"]["invalid_citations"] (lista, vacía si no hubo).
            Si no hay chunks recuperados, no se llama al LLM: se devuelve REFUSAL_PHRASE.
"""
import json
from pathlib import Path

import pytest

from conftest import ROOT, FakeLLM


def _chunk(cid, content="texto", score=0.5):
    from src.hybrid import RetrievedChunk
    src = cid.rsplit("_", 1)[0]
    return RetrievedChunk(chunk_id=cid, source=src, section="Sección", strategy="structure",
                          content=content, score=score)


@pytest.fixture
def CHUNKS():
    return [
        _chunk("hr_policies.md_0", "Matrimonio: 10 días corridos.", 0.03),
        _chunk("hr_policies.md_1", "El estipendio mensual es de $45,000 ARS.", 0.02),
    ]


# ---------------------------------------------------------------- prompts
@pytest.mark.parametrize("name,placeholders", [
    ("generation", ["{question}", "{context}"]),
    ("judge_groundedness", ["{answer}", "{context}"]),
])
def test_prompts_en_yaml(name, placeholders):
    from src.generation import load_prompt
    assert (ROOT / "prompts" / f"{name}.yaml").exists()
    p = load_prompt(name)
    assert {"version", "system", "user_template"} <= set(p)
    for ph in placeholders:
        assert ph in p["user_template"]


def test_prompt_de_generacion_contiene_frase_de_rechazo():
    from src.generation import REFUSAL_PHRASE, load_prompt
    p = load_prompt("generation")
    assert REFUSAL_PHRASE in p["system"] + p["user_template"]


def test_juez_no_recibe_referencia():
    from src.generation import load_prompt
    p = load_prompt("judge_groundedness")
    assert "{reference" not in p["user_template"] and "{respuesta_referencia" not in p["user_template"]


# ---------------------------------------------------------------- helpers
def test_format_context_incluye_ids(CHUNKS):
    from src.generation import format_context
    ctx = format_context(CHUNKS)
    assert "[hr_policies.md_0]" in ctx and "Matrimonio" in ctx
    assert ctx.index("hr_policies.md_0") < ctx.index("hr_policies.md_1")


@pytest.mark.parametrize("text,expected", [
    ("Son 10 días [hr_policies.md_0].", ["hr_policies.md_0"]),
    ("Dato [hr_policies.md_0, it_manual.md_3] y otro [hr_policies.md_0].", ["hr_policies.md_0", "it_manual.md_3"]),
    ("Sin citas.", []),
    ("Ver [finance_processes.md_12][it_manual.md_2]", ["finance_processes.md_12", "it_manual.md_2"]),
])
def test_extract_citations(text, expected):
    from src.generation import extract_citations
    assert extract_citations(text) == expected


def test_is_refusal():
    from src.generation import REFUSAL_PHRASE, is_refusal
    assert is_refusal(REFUSAL_PHRASE)
    assert is_refusal("  " + REFUSAL_PHRASE.upper() + " ")
    assert not is_refusal("Son 10 días corridos [hr_policies.md_0].")


# ---------------------------------------------------------------- generate_answer
def test_contrato_json(CHUNKS):
    from src.generation import generate_answer
    llm = FakeLLM("Te corresponden 10 días corridos [hr_policies.md_0].")
    out = generate_answer("¿Cuántos días por casamiento?", CHUNKS, llm)
    json.dumps(out, ensure_ascii=False)                       # serializable sin transformar
    assert set(out) >= {"user_question", "system_answer", "chunks_related"}
    assert out["user_question"] == "¿Cuántos días por casamiento?"
    assert [c["chunk_id"] for c in out["chunks_related"]] == ["hr_policies.md_0"]
    c = out["chunks_related"][0]
    assert {"chunk_id", "source", "section", "content", "score"} <= set(c)
    assert c["source"] == "hr_policies.md" and c["content"].startswith("Matrimonio")


def test_llm_recibe_pregunta_y_contexto(CHUNKS):
    from src.generation import generate_answer
    llm = FakeLLM("ok [hr_policies.md_1]")
    generate_answer("¿Plata para internet?", CHUNKS, llm)
    user = llm.calls[0]["user"]
    assert "¿Plata para internet?" in user and "[hr_policies.md_1]" in user and "$45,000" in user


def test_cita_inventada_se_descarta(CHUNKS):
    from src.generation import generate_answer
    llm = FakeLLM("Son 10 días [hr_policies.md_0] y además [it_manual.md_9].")
    out = generate_answer("¿casamiento?", CHUNKS, llm)
    assert [c["chunk_id"] for c in out["chunks_related"]] == ["hr_policies.md_0"]
    assert "it_manual.md_9" not in out["system_answer"]
    assert out["meta"]["invalid_citations"] == ["it_manual.md_9"]    # queda registrado para el eval


def test_rechazo_no_cita_chunks(CHUNKS):
    from src.generation import REFUSAL_PHRASE, generate_answer
    out = generate_answer("¿Hay estacionamiento?", CHUNKS, FakeLLM(REFUSAL_PHRASE))
    assert out["system_answer"] == REFUSAL_PHRASE
    assert out["chunks_related"] == []


def test_sin_chunks_no_llama_al_llm():
    from src.generation import REFUSAL_PHRASE, generate_answer
    llm = FakeLLM("no debería llamarse")
    out = generate_answer("¿algo?", [], llm)
    assert llm.calls == [] and out["system_answer"] == REFUSAL_PHRASE and out["chunks_related"] == []
