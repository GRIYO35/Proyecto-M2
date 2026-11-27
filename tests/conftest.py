"""Fixtures compartidas.

Los tests NO llaman a ninguna API: usan un embedder y un LLM falsos, deterministas,
definidos acá (independientes de la implementación). Los tests que sí pegan a la API
real están marcados con @pytest.mark.integration y se saltean salvo RUN_INTEGRATION=1.
"""
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
DATASET_PATH = ROOT / "evals" / "dataset.jsonl"
STRATEGIES = ("fixed", "structure")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------- helpers
def normalize(text: str) -> str:
    """Misma normalización que pide la Clase 5: minúsculas + espacios colapsados."""
    return re.sub(r"\s+", " ", text).strip().lower()


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def load_dataset():
    with open(DATASET_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- fakes
class FakeEmbedder:
    """Embedder determinista: bolsa de palabras hasheada a `dim` posiciones, normalizada.

    Cumple el protocolo que tiene que respetar cualquier embedder del proyecto:
        .model_name: str   .dim: int   .embed(textos: list[str]) -> list[list[float]]
    """

    model_name = "fake-hash-embedder"

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.calls = 0          # cuántas veces se llamó a embed()
        self.texts_seen = 0     # cuántos textos embebió en total

    def _vec(self, text):
        v = [0.0] * self.dim
        for tok in re.findall(r"\w+", strip_accents(text.lower())):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts):
        self.calls += 1
        self.texts_seen += len(texts)
        return [self._vec(t) for t in texts]


class FakeLLM:
    """LLM falso. Protocolo: .generate(system: str, user: str) -> str

    `reply` puede ser un str fijo o una función (system, user) -> str.
    Guarda cada llamada en `self.calls` para inspeccionar qué recibió.
    """

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate(self, system, user):
        self.calls.append({"system": system, "user": user})
        return self.reply(system, user) if callable(self.reply) else self.reply


def cite_first_chunk(system, user):
    """Respuesta falsa que cita el primer chunk_id que aparece en el contexto."""
    m = re.search(r"([a-z_]+\.md_\d+)", user)
    return f"Según la documentación, aplica lo indicado [{m.group(1)}]." if m else "Sin contexto."


# ---------------------------------------------------------------- fixtures
@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_llm_factory():
    return FakeLLM


@pytest.fixture(scope="session")
def corpus_docs():
    from ingest.corpus import load_corpus
    return load_corpus(CORPUS_DIR)


@pytest.fixture(scope="session")
def chunks_by_strategy(corpus_docs):
    from ingest.chunking import chunk_corpus
    return {s: chunk_corpus(corpus_docs, s) for s in STRATEGIES}


@pytest.fixture(scope="session")
def built_index(tmp_path_factory):
    """Índice real de Chroma en un directorio temporal, construido UNA vez con el embedder falso."""
    from ingest.ingest import build_index
    persist_dir = tmp_path_factory.mktemp("chroma")
    embedder = FakeEmbedder()
    for s in STRATEGIES:
        build_index(strategy=s, corpus_dir=CORPUS_DIR, persist_dir=persist_dir, embedder=embedder)
    return {"persist_dir": persist_dir, "embedder": embedder}


@pytest.fixture
def fake_env(tmp_path):
    """Variables de entorno para correr los CLIs por subprocess sin red."""
    env = os.environ.copy()
    env.update({
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "CHROMA_DIR": str(tmp_path / "chroma"),
        "PYTHONIOENCODING": "utf-8",
    })
    return env


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: pega a APIs reales (requiere RUN_INTEGRATION=1 y API key)")
    config.addinivalue_line("markers", "final: chequeos de entrega (README, resultados reales)")


def pytest_collection_modifyitems(config, items):
    if os.getenv("RUN_INTEGRATION") == "1":
        return
    skip = pytest.mark.skip(reason="integración: correr con RUN_INTEGRATION=1")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
