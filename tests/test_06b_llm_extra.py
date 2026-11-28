"""Fase 6 · Tests propios: reintentos con backoff, errores de configuración y registro de uso (sin red)."""
import pytest


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    import src.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)


def _flaky_llm(fallas):
    """LLM que falla con TransientLLMError las primeras `fallas` veces."""
    from src.llm import BaseLLM, TransientLLMError

    class FlakyLLM(BaseLLM):
        provider = "flaky"

        def __init__(self):
            super().__init__("gpt-4.1-mini")
            self.intentos = 0

        def _call(self, system, user):
            self.intentos += 1
            if self.intentos <= fallas:
                raise TransientLLMError("Connection error.")
            return "ok [hr_policies.md_0]", 1000, 100

    return FlakyLLM()


def test_reintenta_errores_de_conexion_y_registra_uso():
    llm = _flaky_llm(fallas=2)
    assert llm.generate("s", "u") == "ok [hr_policies.md_0]"
    call = llm.calls_log[-1]
    assert call.attempts == 3 and call.prompt_tokens == 1000 and call.completion_tokens == 100
    assert call.cost_usd == pytest.approx((1000 * 0.40 + 100 * 1.60) / 1e6)


def test_se_agotan_los_reintentos():
    from src.llm import MAX_ATTEMPTS, LLMUnavailableError
    llm = _flaky_llm(fallas=99)
    with pytest.raises(LLMUnavailableError, match="Connection error"):
        llm.generate("s", "u")
    assert llm.intentos == MAX_ATTEMPTS and llm.calls_log == []


def test_backoff_exponencial_con_tope_y_retry_after():
    from src.llm import MAX_WAIT_S, backoff_wait
    assert 1 <= backoff_wait(0, None) < 2 and 4 <= backoff_wait(2, None) < 5
    assert backoff_wait(10, None) == MAX_WAIT_S
    assert backoff_wait(0, 7.0) == 7.0 and backoff_wait(0, 999) == MAX_WAIT_S


@pytest.mark.parametrize("provider,var", [("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_falta_api_key_da_error_claro_antes_de_llamar(monkeypatch, provider, var):
    from src.llm import LLMConfigError, get_judge_llm, get_llm
    monkeypatch.setenv(var, "")
    for factory in (get_llm, get_judge_llm):
        with pytest.raises(LLMConfigError, match=var):
            factory(provider)


def test_juez_por_defecto_es_haiku_y_generador_gpt(monkeypatch):
    from src.config import get_settings
    for v in ("LLM_PROVIDER", "LLM_MODEL", "JUDGE_PROVIDER", "JUDGE_MODEL"):
        monkeypatch.delenv(v, raising=False)
    s = get_settings()
    assert (s.llm_provider, s.llm_model) == ("openai", "gpt-4.1-mini")
    assert (s.judge_provider, s.judge_model) == ("anthropic", "claude-haiku-5-5")


def test_fake_judge_devuelve_json_del_contrato(monkeypatch):
    import json
    from src.llm import get_judge_llm
    out = json.loads(get_judge_llm("fake").generate("sys", "CONTEXTO:\nx\n\nRESPUESTA A EVALUAR:\nSon 15 días."))
    assert out == {"afirmaciones": [{"texto": "Son 15 días.", "respaldada": True}]}


def test_meta_trae_uso_y_latencias(built_index):
    from src.llm import FakeLLM
    from src.service import answer_question
    out = answer_question("vacaciones", strategy="structure", persist_dir=built_index["persist_dir"],
                          embedder=built_index["embedder"], llm=FakeLLM())
    m = out["meta"]
    assert len(m["llm_calls"]) == 1 and m["llm_calls"][0]["attempts"] == 1
    assert m["prompt_tokens"] > 0 and m["latency_total_s"] >= m["latency_generation_s"] >= 0
    assert m["strategy"] == "structure" and m["mode"] == "hybrid"
    assert [r["cited"] for r in m["retrieved"]].count(True) == len(out["chunks_related"])


def test_indice_inexistente_no_crea_carpeta(tmp_path):
    from src.llm import FakeLLM
    from src.service import IndexNotFoundError, answer_question
    from src.embeddings import FakeEmbedder
    with pytest.raises(IndexNotFoundError):
        answer_question("hola", strategy="structure", persist_dir=tmp_path / "nada",
                        embedder=FakeEmbedder(), llm=FakeLLM())
    assert not (tmp_path / "nada").exists()
