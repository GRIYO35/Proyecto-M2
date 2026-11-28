"""Fase 10 · Tests propios del experimento de stemming: el default no cambia.

snowballstemmer es opcional (no está en requirements.txt: el stemming se descartó, ver README §6), así que
los tests que lo usan se saltean si no está instalado.
"""
import pytest

requiere_stemmer = pytest.mark.skipif(
    __import__("importlib.util").util.find_spec("snowballstemmer") is None,
    reason="snowballstemmer no instalado (dependencia opcional del experimento de stemming)",
)


def test_tokenize_por_defecto_sin_stemming():
    from src.lexical import tokenize
    assert tokenize("Políticas de Contraseñas") == ["politicas", "contrasenas"]


@requiere_stemmer
def test_stemming_une_flexiones_y_respeta_numeros():
    from src.lexical import tokenize
    assert tokenize("vacación", stem=True) == tokenize("vacaciones", stem=True)      # singular/plural
    assert tokenize("licencia", stem=True) == tokenize("licencias", stem=True)
    # Snowball NO une todas las flexiones: "enfermo" -> enferm, "enfermedad" -> enfermed
    assert tokenize("enfermo", stem=True) != tokenize("enfermedad", stem=True)
    assert "2000" in tokenize("USD 2000", stem=True)


@requiere_stemmer
def test_bm25_con_stemming_encuentra_flexion(built_index):
    from src.lexical import BM25Index
    from src.vector_store import VectorStore
    records = VectorStore(built_index["persist_dir"], "structure").get_all()
    sin = BM25Index(records).search("vacación", 3)
    con = BM25Index(records, stem=True).search("vacación", 3)
    top = next(r for r in records if r["chunk_id"] == con[0][0])
    assert sin == [] and "vacaciones" in top["content"].lower()


def test_sin_snowballstemmer_el_error_dice_como_instalarlo(monkeypatch):
    import builtins

    import src.lexical as lx
    real_import = builtins.__import__

    def sin_stemmer(name, *a, **k):
        if name == "snowballstemmer":
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(lx, "_STEMMER", None)
    monkeypatch.setattr(builtins, "__import__", sin_stemmer)
    with pytest.raises(RuntimeError, match="pip install snowballstemmer"):
        lx.tokenize("vacaciones", stem=True)
