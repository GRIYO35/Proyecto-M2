"""Fase 10 · Repo y entrega: configuración, seguridad, README consistente con el runner."""
import json
import re

import pytest

from conftest import ROOT, STRATEGIES

SECRET_PATTERNS = [r"sk-[A-Za-z0-9_\-]{20,}", r"sk-ant-[A-Za-z0-9_\-]{10,}"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "chroma", ".pytest_cache", "node_modules"}


def _repo_files(exts):
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in exts and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            yield p


def test_estructura_modular():
    for d in ("ingest", "src", "evals", "prompts", "data/corpus", "tests"):
        assert (ROOT / d).is_dir(), d
    for f in ("ingest/ingest.py", "ingest/chunking.py", "evals/runner.py", "evals/metrics.py",
              "evals/label_chunks.py", "src/main.py", "src/hybrid.py", "src/lexical.py",
              "src/vector_store.py", "src/embeddings.py", "src/generation.py", "src/llm.py"):
        assert (ROOT / f).is_file(), f


def test_requirements():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("chromadb", "tiktoken", "pyyaml", "python-dotenv", "pytest"):
        assert pkg in req, pkg
    assert "rank-bm25" in req or "rank_bm25" in req


def test_env_example_documentado_y_sin_claves():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for var in ("EMBEDDING_PROVIDER", "LLM_PROVIDER", "OPENAI_API_KEY", "CHROMA_DIR", "STRATEGY", "TOP_K"):
        assert var in text, var
    for pat in SECRET_PATTERNS:
        assert not re.search(pat, text)


def test_gitignore():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in (".env", ".venv", "__pycache__", "data/chroma"):
        assert entry in gi, entry


def test_sin_credenciales_en_el_repo():
    for p in _repo_files({".py", ".yaml", ".yml", ".md", ".txt", ".json", ".jsonl", ".toml", ".example"}):
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            assert not re.search(pat, text), f"posible API key en {p.relative_to(ROOT)}"


# ---------------------------------------------------------------- entrega final
README_SECTIONS = ["setup", "corpus", "chunking", "evals", "decisiones técnicas", "rechazo", "limitaciones", "uso de ia"]


@pytest.mark.final
def test_readme_tiene_las_secciones():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for s in README_SECTIONS:
        assert s in readme, f"README sin sección '{s}'"
    for s in STRATEGIES:
        assert s in readme
    assert '"user_question"' in readme and '"chunks_related"' in readme       # ejemplo de respuesta JSON
    assert "python -m ingest.ingest" in readme and "python -m evals.runner" in readme


@pytest.mark.final
def test_readme_coincide_con_el_runner():
    """Los números de recall del README tienen que ser los que reporta evals/results/latest.json."""
    res_path = ROOT / "evals" / "results" / "latest.json"
    if not res_path.exists():
        pytest.skip("todavía no hay corrida real: python -m evals.runner")
    rep = json.loads(res_path.read_text(encoding="utf-8"))
    if "fake" in rep["config"].get("embedding_model", ""):
        pytest.skip("latest.json es de una corrida con embedder falso")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for s, r in rep["results"].items():
        for metric in ("recall", "precision", "mrr"):
            val = f"{r['retrieval'][metric]:.2f}"
            assert val in readme, f"README no muestra {metric}={val} de '{s}'"
