"""Fase 9 · Tests propios: caché del juez, errores de red por pregunta y percentiles."""
import json

import pytest

from conftest import FakeLLM, cite_first_chunk

JUDGE = '{"afirmaciones":[{"texto":"a","respaldada":true}]}'
MINI = [
    {"id": "T-1", "tipo": "directa", "pregunta": "¿Con cuánta anticipación pido vacaciones?",
     "evidencia": [["al menos 15 días de anticipación"]], "respuesta_referencia": "15 días.",
     "hechos_clave": ["15 días"], "hard_negative": None, "fuera_de_alcance": False,
     "chunks_esperados": {"fixed": [], "structure": []}},
    {"id": "T-2", "tipo": "fuera_de_alcance", "pregunta": "¿Hay estacionamiento?", "evidencia": [],
     "respuesta_referencia": "x", "hechos_clave": [], "hard_negative": None, "fuera_de_alcance": True,
     "chunks_esperados": {"fixed": [], "structure": []}},
]


@pytest.fixture
def mini(tmp_path):
    p = tmp_path / "mini.jsonl"
    p.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in MINI), encoding="utf-8")
    return p


def _run(built_index, mini, llm, judge, cache_dir=None):
    from evals.runner import run_evals
    return run_evals(["structure"], 3, dataset_path=mini, persist_dir=built_index["persist_dir"],
                     embedder=built_index["embedder"], llm=llm, judge_llm=judge, cache_dir=cache_dir)


def test_cache_no_vuelve_a_pagar_generador_ni_juez(built_index, mini, tmp_path):
    cache = tmp_path / "cache"
    llm1, judge1 = FakeLLM(cite_first_chunk), FakeLLM(JUDGE)
    rep1 = _run(built_index, mini, llm1, judge1, cache)
    llm2, judge2 = FakeLLM(cite_first_chunk), FakeLLM('{"afirmaciones":[{"texto":"a","respaldada":false}]}')
    rep2 = _run(built_index, mini, llm2, judge2, cache)
    assert len(llm1.calls) == 2 and len(judge1.calls) == 2
    assert llm2.calls == [] and judge2.calls == []                     # todo salió de la caché
    g1, g2 = rep1["results"]["structure"]["generation"], rep2["results"]["structure"]["generation"]
    assert g1["faithfulness"] == g2["faithfulness"] == 1.0              # mismo veredicto aunque el juez "cambie"
    assert rep2["config"]["cache_hits"] == 4


def test_sin_cache_por_defecto(built_index, mini):
    judge = FakeLLM(JUDGE)
    _run(built_index, mini, FakeLLM(cite_first_chunk), judge)
    _run(built_index, mini, FakeLLM(cite_first_chunk), judge)
    assert len(judge.calls) == 4


def test_error_de_red_queda_registrado_y_no_corta_la_corrida(built_index, mini):
    class Caido:
        def generate(self, system, user):
            raise ConnectionError("Connection error.")
    rep = _run(built_index, mini, Caido(), FakeLLM(JUDGE))
    g = rep["results"]["structure"]["generation"]
    assert g["n_errors"] == 2 and g["faithfulness"] is None
    assert g["correct_refusal_rate"] == 0.0           # un error no cuenta como rechazo correcto
    assert all("Connection error" in r["generation"]["error"] for r in rep["results"]["structure"]["per_question"])


def test_juez_con_json_roto_no_inventa_puntaje(built_index, mini):
    rep = _run(built_index, mini, FakeLLM(cite_first_chunk), FakeLLM("no es json"))
    g = rep["results"]["structure"]["generation"]
    assert g["faithfulness"] is None and g["n_judged"] == 2 and g["n_judge_unparsed"] == 2


def test_percentil_rango_mas_cercano():
    from evals.runner import percentile
    vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(vals, 50) == 5 and percentile(vals, 95) == 10 and percentile([], 50) is None
