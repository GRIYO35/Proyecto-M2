"""Fase 11 · Tests propios: ajustes pedidos en la devolución del M2.

1. La CLI imprime exactamente {user_question, system_answer, chunks_related}; `meta` va al registro
   (logs/consultas.jsonl) y, con --verbose, a stderr.
2. Evaluador {"score": 0..10, "reason"} armado con las métricas existentes (sin LLM nuevo).
3. `--max-tokens` en la ingesta, para el experimento de chunking de README §5.
"""
import json

import pytest

from conftest import CORPUS_DIR, FakeEmbedder, FakeLLM, cite_first_chunk

VEREDICTO_OK = json.dumps({"afirmaciones": [{"texto": "Son 15 días.", "respaldada": True},
                                            {"texto": "Se pide en People.", "respaldada": True}]})
VEREDICTO_MEDIO = json.dumps({"afirmaciones": [{"texto": "Son 15 días.", "respaldada": True},
                                               {"texto": "Se paga con el aguinaldo.", "respaldada": False}]})
RECHAZO = "No encontré esa información en la documentación oficial de Nubbix."


# ---------------------------------------------------------------- 1. salida de la CLI
@pytest.fixture
def cli(built_index, monkeypatch, tmp_path):
    import src.main as main_mod
    import src.service as service
    from src.llm import FakeLLM as FakeLLMProductivo
    monkeypatch.setenv("CHROMA_DIR", str(built_index["persist_dir"]))
    monkeypatch.setattr(service, "get_embedder", lambda: built_index["embedder"])
    monkeypatch.setattr(service, "get_llm", FakeLLMProductivo)
    monkeypatch.setattr(main_mod, "LOG_CONSULTAS", tmp_path / "logs" / "consultas.jsonl")
    return main_mod


def test_cli_imprime_exactamente_las_tres_claves(cli, capsys):
    assert cli.main(["¿Con cuánta anticipación pido vacaciones?", "--strategy", "structure"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert list(out) == ["user_question", "system_answer", "chunks_related"]


def test_meta_va_al_registro(cli, capsys):
    cli.main(["vacaciones", "--strategy", "structure"])
    cli.main(["home office", "--strategy", "structure"])
    lineas = cli.LOG_CONSULTAS.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 2                                   # se agrega, no se pisa
    rec = json.loads(lineas[0])
    assert rec["user_question"] == "vacaciones" and rec["timestamp"]
    assert rec["meta"]["strategy"] == "structure" and rec["meta"]["retrieved"]


def test_verbose_imprime_meta_en_stderr(cli, capsys):
    cli.main(["vacaciones", "--strategy", "structure", "--verbose"])
    cap = capsys.readouterr()
    assert "meta" not in json.loads(cap.out)                  # stdout sigue siendo el contrato
    assert json.loads(cap.err)["meta"]["mode"] == "hybrid"


def test_registro_que_falla_no_rompe_la_respuesta(cli, capsys, tmp_path):
    bloqueo = tmp_path / "archivo"
    bloqueo.write_text("x")
    cli.LOG_CONSULTAS = bloqueo / "consultas.jsonl"           # el padre es un archivo: no se puede crear
    assert cli.main(["vacaciones", "--strategy", "structure"]) == 0
    assert json.loads(capsys.readouterr().out)["system_answer"]


def test_answer_question_conserva_meta(built_index):
    from src.service import answer_question, respuesta_publica
    out = answer_question("vacaciones", strategy="structure", persist_dir=built_index["persist_dir"],
                          embedder=built_index["embedder"], llm=FakeLLM(cite_first_chunk))
    assert "meta" in out                                      # el runner y los tests de fase 6 lo usan
    assert set(respuesta_publica(out)) == {"user_question", "system_answer", "chunks_related"}


# ---------------------------------------------------------------- 2. evaluador
def _puntuar(**kw):
    from evals.evaluador import puntuar
    base = dict(respuesta="Son 15 días [hr_policies.md_0].", veredicto=VEREDICTO_OK,
                ids_citados=["hr_policies.md_0"], ids_recuperados=["hr_policies.md_0", "it_manual.md_1"])
    return puntuar(**(base | kw))


def test_respuesta_perfecta_vale_10():
    r = _puntuar()
    assert r == {"score": 10, "reason": r["reason"]} and "2/2 afirmaciones respaldadas" in r["reason"]


def test_afirmacion_no_respaldada_baja_el_score_y_se_nombra():
    r = _puntuar(veredicto=VEREDICTO_MEDIO)
    assert r["score"] == round(10 * (0.75 * 0.5 + 0.25))      # 6
    assert "«Se paga con el aguinaldo.»" in r["reason"]


def test_hechos_clave_cuentan_si_hay_referencia():
    r = _puntuar(hechos_clave=["15 días", "portal de People"])
    assert r["score"] == round(10 * (0.6 + 0.2 + 0.2 * 0.5))  # 9
    assert "Hechos clave 1/2 (falta: portal de People)" in r["reason"]


def test_sin_citas_o_citas_inventadas_penalizan():
    assert _puntuar(ids_citados=[])["score"] == 8
    r = _puntuar(citas_descartadas=["it_manual.md_9"])
    assert r["score"] == 8 and "it_manual.md_9" in r["reason"]


@pytest.mark.parametrize("fuera, esperado", [(True, 10), (False, 0), (None, 10)])
def test_rechazo(fuera, esperado):
    r = _puntuar(respuesta=RECHAZO, veredicto=None, ids_citados=[], fuera_de_alcance=fuera)
    assert r["score"] == esperado and r["reason"]


def test_responder_fuera_de_alcance_vale_0():
    assert _puntuar(fuera_de_alcance=True)["score"] == 0


def test_veredicto_invalido_no_inventa_score():
    assert _puntuar(veredicto="no es json") is None


def test_score_siempre_entero_entre_0_y_10():
    for v in (VEREDICTO_OK, VEREDICTO_MEDIO):
        for citados in ([], ["hr_policies.md_0"]):
            s = _puntuar(veredicto=v, ids_citados=citados, hechos_clave=["nada que ver"])["score"]
            assert isinstance(s, int) and 0 <= s <= 10


def test_evaluar_juzga_con_el_contexto_recuperado(built_index):
    from evals.evaluador import evaluar
    from src.service import responder_con_contexto
    out, chunks = responder_con_contexto("vacaciones", strategy="structure", persist_dir=built_index["persist_dir"],
                                         embedder=built_index["embedder"], llm=FakeLLM(cite_first_chunk))
    juez = FakeLLM(VEREDICTO_OK)
    r = evaluar(out, chunks, juez)
    assert r["score"] == 10
    assert chunks[-1].chunk_id in juez.calls[0]["user"]       # el juez ve todo el top-k, no sólo lo citado


def test_runner_agrega_evaluacion_por_pregunta(built_index, tmp_path):
    from evals.runner import run_evals
    ds = tmp_path / "ds.jsonl"
    ds.write_text(json.dumps({"id": "T-1", "tipo": "directa", "pregunta": "vacaciones", "fuera_de_alcance": False,
                              "evidencia": [["al menos 15 días de anticipación"]], "hechos_clave": ["15 días"]}),
                  encoding="utf-8")
    rep = run_evals(["structure"], 4, dataset_path=ds, persist_dir=built_index["persist_dir"],
                    embedder=built_index["embedder"], llm=FakeLLM(cite_first_chunk), judge_llm=FakeLLM(VEREDICTO_OK))
    res = rep["results"]["structure"]
    ev = res["per_question"][0]["generation"]["evaluacion"]
    assert set(ev) == {"score", "reason"} and 0 <= ev["score"] <= 10
    assert res["generation"]["score"] == ev["score"]


# ---------------------------------------------------------------- 3. ingesta con --max-tokens
def test_build_index_acepta_max_tokens(tmp_path):
    from ingest.ingest import build_index
    emb = FakeEmbedder()
    n_default = build_index("structure", CORPUS_DIR, tmp_path / "a", emb)
    n_chico = build_index("structure", CORPUS_DIR, tmp_path / "b", emb, max_tokens=155)
    assert n_default == 18 and n_chico == 20
