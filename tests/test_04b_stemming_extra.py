"""Fase 10 · Tests propios del experimento de stemming: el default no cambia."""


def test_tokenize_por_defecto_sin_stemming():
    from src.lexical import tokenize
    assert tokenize("Políticas de Contraseñas") == ["politicas", "contrasenas"]


def test_stemming_une_flexiones_y_respeta_numeros():
    from src.lexical import tokenize
    assert tokenize("vacación", stem=True) == tokenize("vacaciones", stem=True)      # singular/plural
    assert tokenize("licencia", stem=True) == tokenize("licencias", stem=True)
    # Snowball NO une todas las flexiones: "enfermo" -> enferm, "enfermedad" -> enfermed
    assert tokenize("enfermo", stem=True) != tokenize("enfermedad", stem=True)
    assert "2000" in tokenize("USD 2000", stem=True)


def test_bm25_con_stemming_encuentra_flexion(built_index):
    from src.lexical import BM25Index
    from src.vector_store import VectorStore
    records = VectorStore(built_index["persist_dir"], "structure").get_all()
    sin = BM25Index(records).search("vacación", 3)
    con = BM25Index(records, stem=True).search("vacación", 3)
    top = next(r for r in records if r["chunk_id"] == con[0][0])
    assert sin == [] and "vacaciones" in top["content"].lower()
