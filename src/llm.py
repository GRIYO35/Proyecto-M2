"""Clientes de LLM con una interfaz mínima: `.generate(system, user) -> str`.

Providers: openai, anthropic y fake (determinista, sin red). Los reintentos con backoff
exponencial están acá, una sola vez (los SDK se crean con max_retries=0): la red tira "Connection error" seguido y un reintento con espera lo resuelve.

Cada llamada queda registrada en `.calls_log` (tokens, latencia, intentos, costo) para que
el servicio la ponga en `meta` y el runner sume costos y latencias.
"""

import logging
import os
import random
import re
import time
from dataclasses import asdict, dataclass

from src.config import get_settings

log = logging.getLogger("llm")

MAX_ATTEMPTS = 4          # 1 intento + 3 reintentos
BACKOFF_BASE_S = 1.0      # esperas de 1, 2, 4 s (+ jitter)
MAX_WAIT_S = 30.0         # tope, aunque Retry-After pida más
TIMEOUT_S = 60.0

# Precios de referencia (USD por millón de tokens) a noviembre de 2026; verificar en la página oficial de cada
# proveedor. Tupla (entrada, salida).
PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


class LLMConfigError(RuntimeError):
    """Falta la API key o el provider no existe. No se reintenta."""


class TransientLLMError(RuntimeError):
    """Rate limit, 5xx, timeout o falla de conexión: se reintenta.

    Attributes:
        retry_after_s: espera sugerida por el header Retry-After, si vino.
    """

    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class LLMUnavailableError(RuntimeError):
    """Se agotaron los reintentos o la API rechazó la request de forma definitiva."""


@dataclass
class LLMCall:
    """Registro de una llamada (incluye las esperas entre reintentos en la latencia)."""

    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    attempts: int
    cost_usd: float

    def to_dict(self) -> dict:
        """El registro como dict serializable."""
        return asdict(self)


def backoff_wait(attempt: int, retry_after_s: float | None) -> float:
    """Segundos a esperar antes del reintento `attempt` (desde 0).

    Retry-After tiene prioridad (el proveedor conoce su carga); si no viene, exponencial
    con jitter para no reintentar todos a la vez. Siempre con tope MAX_WAIT_S.
    """
    if retry_after_s is not None:
        return min(retry_after_s, MAX_WAIT_S)
    return min(BACKOFF_BASE_S * 2**attempt + random.uniform(0, 1), MAX_WAIT_S)


def _retry_after(response) -> float | None:
    """Lee el header Retry-After en segundos (None si no viene o es una fecha)."""
    try:
        value = response.headers.get("retry-after") if response is not None else None
        return float(value) if value is not None else None
    except (ValueError, AttributeError):
        return None


def _cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Costo en USD según PRICES (0 si el modelo no tiene precio cargado)."""
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000


class BaseLLM:
    """Reintentos, medición y registro comunes; cada provider implementa `_call`."""

    provider = "base"

    def __init__(self, model: str):
        """Args:
        model: id del modelo.
        """
        self.model = model
        self.calls_log: list[LLMCall] = []

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        """Una sola llamada a la API: (texto, prompt_tokens, completion_tokens).

        Raises:
            TransientLLMError: si conviene reintentar.
            LLMUnavailableError: si es un error definitivo.
        """
        raise NotImplementedError

    def generate(self, system: str, user: str) -> str:
        """Llama al modelo con reintentos y registra la llamada en `calls_log`.

        Args:
            system: system prompt.
            user: mensaje del usuario (pregunta + contexto).

        Returns:
            El texto de la respuesta.

        Raises:
            LLMUnavailableError: si fallan todos los intentos o el error es definitivo.
        """
        start = time.perf_counter()
        for attempt in range(MAX_ATTEMPTS):
            try:
                text, p_tok, c_tok = self._call(system, user)
                break
            except TransientLLMError as e:
                if attempt == MAX_ATTEMPTS - 1:
                    raise LLMUnavailableError(
                        f"no se pudo contactar al proveedor {self.provider} después de {MAX_ATTEMPTS} intentos; "
                        f"último error: {e}"
                    ) from e
                wait = backoff_wait(attempt, e.retry_after_s)
                log.warning("[%s] intento %d/%d falló (%s); reintento en %.1fs", self.provider, attempt + 1, MAX_ATTEMPTS, e, wait)
                time.sleep(wait)
        self.calls_log.append(LLMCall(self.provider, self.model, p_tok, c_tok, time.perf_counter() - start,
                                      attempt + 1, _cost(self.model, p_tok, c_tok)))
        return text


class OpenAILLM(BaseLLM):
    """Chat Completions de OpenAI con temperature=0."""

    provider = "openai"

    def __init__(self, model: str = "gpt-4.1-mini", max_tokens: int = 1024):
        """Crea el cliente.

        Args:
            model: modelo de OpenAI.
            max_tokens: tope de la respuesta.

        Raises:
            LLMConfigError: si falta OPENAI_API_KEY.
        """
        if not os.getenv("OPENAI_API_KEY"):
            raise LLMConfigError("Falta OPENAI_API_KEY en el .env (provider openai).")
        import openai

        super().__init__(model)
        self.max_tokens = max_tokens
        self._openai = openai
        self._client = openai.OpenAI(max_retries=0, timeout=TIMEOUT_S)

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        """Una llamada a Chat Completions, con los errores traducidos."""
        oa = self._openai
        try:
            r = self._client.chat.completions.create(
                model=self.model, temperature=0, max_tokens=self.max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
        except oa.RateLimitError as e:
            raise TransientLLMError(f"rate limit (429): {e}", _retry_after(e.response)) from e
        except oa.APIStatusError as e:
            if e.status_code >= 500:
                raise TransientLLMError(f"error del servidor ({e.status_code})", _retry_after(e.response)) from e
            raise LLMUnavailableError(f"openai rechazó la request ({e.status_code}): {e.message}") from e
        except oa.APIConnectionError as e:  # incluye timeouts
            raise TransientLLMError(f"falla de conexión: {e}") from e
        return r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens


class AnthropicLLM(BaseLLM):
    """Messages API de Anthropic.

    Los modelos 5.5 no aceptan `temperature` distinto del default (la API responde 400):
    la variabilidad se acota con `effort` (low para generar, medium para juzgar).
    """

    provider = "anthropic"

    def __init__(self, model: str = "claude-haiku-5-5", max_tokens: int = 2048, effort: str = "low"):
        """Crea el cliente.

        Args:
            model: modelo de Anthropic.
            max_tokens: tope de la respuesta (incluye el razonamiento, que Haiku 5.5 hace por defecto).
            effort: "low" | "medium" | "high".

        Raises:
            LLMConfigError: si falta ANTHROPIC_API_KEY.
        """
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise LLMConfigError("Falta ANTHROPIC_API_KEY en el .env (provider anthropic).")
        import anthropic

        super().__init__(model)
        self.max_tokens = max_tokens
        self.effort = effort
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(max_retries=0, timeout=TIMEOUT_S)

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        """Una llamada a Messages, con los errores traducidos; devuelve sólo los bloques de texto."""
        an = self._anthropic
        try:
            r = self._client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                output_config={"effort": self.effort},
                messages=[{"role": "user", "content": user}],
            )
        except an.RateLimitError as e:
            raise TransientLLMError(f"rate limit (429): {e}", _retry_after(e.response)) from e
        except an.APIStatusError as e:
            if e.status_code >= 500:
                raise TransientLLMError(f"error del servidor ({e.status_code})", _retry_after(e.response)) from e
            raise LLMUnavailableError(f"anthropic rechazó la request ({e.status_code}): {e.message}") from e
        except an.APIConnectionError as e:  # incluye timeouts
            raise TransientLLMError(f"falla de conexión: {e}") from e
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens


class FakeLLM(BaseLLM):
    """Generador determinista sin red: cita el primer chunk del contexto o se abstiene."""

    provider = "fake"

    def __init__(self, model: str = "fake-llm"):
        """Args:
        model: nombre informativo.
        """
        super().__init__(model)

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        """Cita el primer chunk_id del mensaje; sin contexto devuelve la frase de rechazo."""
        from src.generation import REFUSAL_PHRASE

        m = re.search(r"\[([a-z_]+\.md_\d+)\]", user)
        text = f"Según la documentación, aplica lo indicado [{m.group(1)}]." if m else REFUSAL_PHRASE
        return text, len(user.split()), len(text.split())


class FakeJudgeLLM(BaseLLM):
    """Juez determinista sin red: toma la respuesta entera como una afirmación respaldada."""

    provider = "fake"

    def __init__(self, model: str = "fake-judge"):
        """Args:
        model: nombre informativo.
        """
        super().__init__(model)

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        """Devuelve el JSON del contrato del juez con una afirmación respaldada."""
        import json

        answer = user.split("RESPUESTA A EVALUAR:", 1)[-1].strip()
        text = json.dumps({"afirmaciones": [{"texto": answer, "respaldada": True}]}, ensure_ascii=False)
        return text, len(user.split()), len(text.split())


def _build(provider: str, model: str, effort: str, judge: bool) -> BaseLLM:
    """Instancia el provider pedido."""
    if provider == "fake":
        return FakeJudgeLLM() if judge else FakeLLM()
    if provider == "openai":
        return OpenAILLM(model)
    if provider == "anthropic":
        return AnthropicLLM(model, effort=effort)
    raise LLMConfigError(f"Provider de LLM desconocido: {provider!r}; opciones: openai, anthropic, fake")


def get_llm(provider: str | None = None, model: str | None = None) -> BaseLLM:
    """LLM de generación (LLM_PROVIDER / LLM_MODEL).

    Args:
        provider: "openai" | "anthropic" | "fake"; None = LLM_PROVIDER.
        model: id del modelo; None = LLM_MODEL.

    Returns:
        El cliente.

    Raises:
        LLMConfigError: provider desconocido o falta la API key.
    """
    s = get_settings()
    return _build(provider or s.llm_provider, model or s.llm_model, effort="low", judge=False)


def get_judge_llm(provider: str | None = None, model: str | None = None) -> BaseLLM:
    """LLM juez de groundedness (JUDGE_PROVIDER / JUDGE_MODEL; por defecto Claude Haiku).

    Args:
        provider: "anthropic" | "openai" | "fake"; None = JUDGE_PROVIDER.
        model: id del modelo; None = JUDGE_MODEL.

    Returns:
        El cliente.

    Raises:
        LLMConfigError: provider desconocido o falta la API key.
    """
    s = get_settings()
    return _build(provider or s.judge_provider, model or s.judge_model, effort="medium", judge=True)


def usage_since(llm, start: int) -> list[dict]:
    """Llamadas registradas por `llm` desde la posición `start` de su `calls_log`.

    Args:
        llm: cualquier LLM; si no tiene `calls_log` (p. ej. un fake de los tests) devuelve [].
        start: largo de `calls_log` antes de la operación.

    Returns:
        Lista de dicts de LLMCall.
    """
    return [c.to_dict() for c in getattr(llm, "calls_log", [])[start:]]
