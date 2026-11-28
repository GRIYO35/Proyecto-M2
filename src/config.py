"""Configuración del proyecto leída de variables de entorno (.env vía python-dotenv).

Un único lugar para los defaults: el resto del código pide `get_settings()` en vez de
leer `os.environ` suelto. Las claves de API no pasan por acá: las lee cada cliente.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
PROMPTS_DIR = ROOT / "prompts"
STRATEGIES = ("fixed", "structure")


@dataclass(frozen=True)
class Settings:
    """Valores de configuración ya validados.

    Attributes:
        embedding_provider: "openai" | "local" | "fake".
        embedding_model: nombre del modelo de embeddings.
        llm_provider: "openai" | "anthropic" | "fake".
        llm_model: modelo de generación.
        judge_provider: "anthropic" | "openai" | "fake" (otra familia que el generador: evita autoevaluación).
        judge_model: modelo del juez de groundedness.
        chroma_dir: carpeta del índice persistente (absoluta).
        strategy: estrategia de chunking por defecto al consultar.
        top_k: cantidad de chunks que recibe el LLM.
    """

    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    judge_provider: str
    judge_model: str
    chroma_dir: Path
    strategy: str
    top_k: int


def _resolve(path: str) -> Path:
    """Devuelve `path` absoluto; si es relativo, lo toma desde la raíz del repo."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def get_settings() -> Settings:
    """Lee la configuración del entorno (cargando `.env` si existe) con sus defaults.

    Returns:
        Settings con los valores actuales.

    Raises:
        ValueError: si STRATEGY no es una estrategia conocida o TOP_K no es un entero >= 1.
    """
    load_dotenv(ROOT / ".env")
    strategy = os.getenv("STRATEGY", "structure")
    if strategy not in STRATEGIES:
        raise ValueError(f"STRATEGY={strategy!r} inválida; opciones: {', '.join(STRATEGIES)}")
    try:
        top_k = int(os.getenv("TOP_K", "4"))
    except ValueError as e:
        raise ValueError(f"TOP_K tiene que ser entero: {os.getenv('TOP_K')!r}") from e
    if top_k < 1:
        raise ValueError(f"TOP_K tiene que ser >= 1: {top_k}")
    return Settings(
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "openai"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        llm_provider=os.getenv("LLM_PROVIDER", "openai"),
        llm_model=os.getenv("LLM_MODEL", "gpt-4.1-mini"),
        judge_provider=os.getenv("JUDGE_PROVIDER", "anthropic"),
        judge_model=os.getenv("JUDGE_MODEL", "claude-haiku-5-5"),
        chroma_dir=_resolve(os.getenv("CHROMA_DIR", "data/chroma")),
        strategy=strategy,
        top_k=top_k,
    )
