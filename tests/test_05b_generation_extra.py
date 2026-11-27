"""Fase 5 · Tests propios (no del contrato original): bordes del rechazo y de las citas."""
import pytest

from conftest import FakeLLM


def _chunk(cid, content="texto"):
    from src.hybrid import RetrievedChunk
    return RetrievedChunk(chunk_id=cid, source=cid.rsplit("_", 1)[0], section="Sección",
                          strategy="structure", content=content, score=0.03)


@pytest.mark.parametrize("text", [
    # respuesta parcial: contesta una parte y menciona que falta otra
    "Tenés 10 días por matrimonio [hr_policies.md_0]. La documentación no especifica si se pueden partir.",
    # contiene la frase de rechazo en el medio: no es una abstención pura
    "Sobre el monto, no encontré esa información en la documentación oficial de Nubbix, pero el plazo es 30 días [finance_processes.md_0].",
    # algo parecido, con otras palabras
    "No encontré información sobre eso.",
    # la frase seguida de una sugerencia
    "No encontré esa información en la documentación oficial de Nubbix. Consultá con People.",
])
def test_is_refusal_falso_si_no_es_exactamente_la_frase(text):
    from src.generation import is_refusal
    assert not is_refusal(text)


@pytest.mark.parametrize("text", [
    "No encontré esa información en la documentación oficial de Nubbix",     # sin punto final
    "no encontré esa información en la documentación oficial de nubbix.\n",  # minúsculas y salto
    "No encontre esa informacion en la documentacion oficial de Nubbix!",    # sin tildes
])
def test_is_refusal_tolera_formato(text):
    from src.generation import is_refusal
    assert is_refusal(text)


def test_respuesta_parcial_conserva_texto_y_citas():
    from src.generation import generate_answer
    text = "Tenés 10 días [hr_policies.md_0]. La documentación no especifica si se pueden partir."
    out = generate_answer("¿Días por casamiento y se pueden partir?", [_chunk("hr_policies.md_0")], FakeLLM(text))
    assert out["system_answer"] == text
    assert out["meta"]["refusal"] is False
    assert [c["chunk_id"] for c in out["chunks_related"]] == ["hr_policies.md_0"]


def test_cita_inventada_dentro_de_un_grupo_deja_las_validas():
    from src.generation import generate_answer
    llm = FakeLLM("Son 10 días [hr_policies.md_0, it_manual.md_9].")
    out = generate_answer("¿casamiento?", [_chunk("hr_policies.md_0")], llm)
    assert out["system_answer"] == "Son 10 días [hr_policies.md_0]."
    assert out["meta"]["invalid_citations"] == ["it_manual.md_9"]


def test_respuesta_sin_citas_queda_marcada():
    from src.generation import generate_answer
    out = generate_answer("¿casamiento?", [_chunk("hr_policies.md_0")], FakeLLM("Son 10 días."))
    assert out["chunks_related"] == [] and out["meta"]["uncited"] is True and out["meta"]["refusal"] is False
