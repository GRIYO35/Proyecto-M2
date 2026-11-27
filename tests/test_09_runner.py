"""Fase 9 · Suite de evals (evals/runner.py): retrieval y generación por separado, por estrategia.

Contrato:
    run_evals(strategies, top_k, *, dataset_path, persist_dir, embedder,
              llm=None, judge_llm=None, skip_generation=False, mode="hybrid") -> dict
    {
      "config": {"top_k", "mode", "n_questions", "embedding_model", "dataset"},
      "results": {
        "<estrategia>": {
          "retrieval": {"precision", "recall", "hit_rate", "mrr", "n"},     # sólo preguntas con evidencia
          "retrieval_by_type": {"<tipo>": {"precision", "recall", "hit_rate", "mrr", "n"}},
          "generation": None | {"faithfulness", "citation_validity", "key_facts",
                                "correct_refusal_rate", "false_refusal_rate", "n_judged"},
          "per_question": [{"id", "tipo", "retrieved_ids", ...}]
        }
      }
    }
    - El juez sólo se llama para respuestas que NO son rechazo (una abstención no tiene afirmaciones).
    - CLI: python -m evals.runner [--strategies fixed structure] [--top-k N] [--mode hybrid]
                                  [--skip-generation] [--output evals/results/latest.json]
                                  [--dataset evals/dataset.jsonl]
    - citation_validity = fracción de respuestas (no rechazo) sin citas inventadas
      (usa out["meta"]["invalid_citations"] que devuelve generate_answer).
      Imprime una tabla resumen por stdout y guarda el JSON completo en --output.
"""
import json
import subprocess
import sys

import pytest

from conftest import ROOT, STRATEGIES, FakeLLM, cite_first_chunk

MINI = [
    {"id": "T-1", "tipo": "directa", "pregunta": "¿Con cuánta anticipación pido vacaciones?",
     "evidencia": [["al menos 15 días de anticipación"]], "respuesta_referencia": "15 días.",
     "hechos_clave": ["15 días"], "hard_negative": None, "fuera_de_alcance": False,
     "chunks_esperados": {"fixed": [], "structure": []}},
    {"id": "T-2", "tipo": "termino_exacto", "pregunta": "¿Dónde aviso si me enfermo? people-avisos",
     "evidencia": [["#people-avisos"]], "respuesta_referencia": "En #people-avisos.",
     "hechos_clave": ["#people-avisos"], "hard_negative": None, "fuera_de_alcance": False,
     "chunks_esperados": {"fixed": [], "structure": []}},
    {"id": "T-3", "tipo": "fuera_de_alcance", "pregunta": "¿Hay estacionamiento para empleados?",
     "evidencia": [], "respuesta_referencia": "No está en la documentación.",
     "hechos_clave": [], "hard_negative": None, "fuera_de_alcance": True,
     "chunks_esperados": {"fixed": [], "structure": []}},
]

JUDGE = '{"afirmaciones":[{"texto":"a","respaldada":true},{"texto":"b","respaldada":false}]}'


@pytest.fixture
def mini_dataset(tmp_path):
    p = tmp_path / "mini.jsonl"
    p.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in MINI), encoding="utf-8")
    return p


def test_solo_retrieval(built_index, mini_dataset):
    from evals.runner import run_evals
    rep = run_evals(list(STRATEGIES), 3, dataset_path=mini_dataset, persist_dir=built_index["persist_dir"],
                    embedder=built_index["embedder"], skip_generation=True)
    assert rep["config"]["top_k"] == 3 and rep["config"]["n_questions"] == 3
    for s in STRATEGIES:
        r = rep["results"][s]
        assert r["generation"] is None
        assert r["retrieval"]["n"] == 2                          # la fuera de alcance no cuenta para retrieval
        for key in ("precision", "recall", "hit_rate", "mrr"):
            assert 0.0 <= r["retrieval"][key] <= 1.0
        assert set(r["retrieval_by_type"]) == {"directa", "termino_exacto"}
        assert len(r["per_question"]) == 3


def test_retrieval_y_generacion_separados(built_index, mini_dataset):
    from evals.runner import run_evals
    judge = FakeLLM(JUDGE)
    rep = run_evals(["structure"], 3, dataset_path=mini_dataset, persist_dir=built_index["persist_dir"],
                    embedder=built_index["embedder"], llm=FakeLLM(cite_first_chunk), judge_llm=judge)
    g = rep["results"]["structure"]["generation"]
    assert g["faithfulness"] == pytest.approx(0.5)
    assert g["citation_validity"] == 1.0
    assert g["correct_refusal_rate"] == 0.0          # el fake nunca se abstiene
    assert g["false_refusal_rate"] == 0.0
    assert g["n_judged"] == 3 and len(judge.calls) == 3


def test_juez_no_se_llama_en_rechazos(built_index, mini_dataset):
    from evals.runner import run_evals
    from src.generation import REFUSAL_PHRASE
    judge = FakeLLM(JUDGE)
    rep = run_evals(["structure"], 3, dataset_path=mini_dataset, persist_dir=built_index["persist_dir"],
                    embedder=built_index["embedder"], llm=FakeLLM(REFUSAL_PHRASE), judge_llm=judge)
    g = rep["results"]["structure"]["generation"]
    assert judge.calls == []
    assert g["faithfulness"] is None
    assert g["correct_refusal_rate"] == 1.0          # 1/1 fuera de alcance rechazada
    assert g["false_refusal_rate"] == 1.0            # 2/2 con respuesta también rechazadas


def test_juez_recibe_contexto_y_respuesta_no_referencia(built_index, mini_dataset):
    from evals.runner import run_evals
    judge = FakeLLM(JUDGE)
    run_evals(["structure"], 3, dataset_path=mini_dataset, persist_dir=built_index["persist_dir"],
              embedder=built_index["embedder"], llm=FakeLLM(cite_first_chunk), judge_llm=judge)
    user = judge.calls[0]["user"]
    assert "Según la documentación" in user                         # la respuesta
    assert "No está en la documentación." not in user                # la referencia de T-3 nunca llega al juez


@pytest.mark.parametrize("mode", ["vector", "lexical"])
def test_otros_modos(built_index, mini_dataset, mode):
    from evals.runner import run_evals
    rep = run_evals(["structure"], 3, dataset_path=mini_dataset, persist_dir=built_index["persist_dir"],
                    embedder=built_index["embedder"], skip_generation=True, mode=mode)
    assert rep["config"]["mode"] == mode


def test_cli_runner(fake_env, tmp_path, mini_dataset):
    ing = subprocess.run([sys.executable, "-m", "ingest.ingest", "--strategy", "all", "--reset"],
                         cwd=ROOT, env=fake_env, capture_output=True, text=True, encoding="utf-8")
    assert ing.returncode == 0, ing.stderr
    out = tmp_path / "res.json"
    r = subprocess.run([sys.executable, "-m", "evals.runner", "--strategies", "fixed", "structure",
                        "--top-k", "4", "--skip-generation", "--output", str(out),
                        "--dataset", str(mini_dataset)],
                       cwd=ROOT, env=fake_env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert set(rep["results"]) == set(STRATEGIES) and rep["config"]["top_k"] == 4
    assert "recall" in r.stdout.lower()
