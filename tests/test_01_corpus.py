"""Fase 1 · Corpus: los tres documentos están, sin modificar, y se cargan con su metadata."""
import hashlib

from conftest import CORPUS_DIR

# sha256 de cada archivo con saltos de línea normalizados a \n (así no rompe en Windows con CRLF)
EXPECTED_HASHES = {
    "hr_policies.md": "1233f34807badbc12fe2666fc3dbb44331fdb56e662fd8bfec9619a1315c78ee",
    "it_manual.md": "65f92df2e93fdb1777c4c1f8fa74b90e5af777e558cb861d5248ad2204bf2777",
    "finance_processes.md": "b8d558ced1f16eb5138f3609488edfb27ac83fa01e70a2764b47ba116f90ae99",
}


def _hash(path):
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_los_tres_documentos_existen_sin_modificar():
    for name, expected in EXPECTED_HASHES.items():
        path = CORPUS_DIR / name
        assert path.exists(), f"Falta {path}"
        assert _hash(path) == expected, f"{name} fue modificado: la consigna pide el corpus sin cambios"


def test_load_corpus_devuelve_un_documento_por_archivo(corpus_docs):
    assert sorted(d.source for d in corpus_docs) == sorted(EXPECTED_HASHES)


def test_documento_tiene_titulo_texto_y_hash(corpus_docs):
    hr = next(d for d in corpus_docs if d.source == "hr_policies.md")
    assert hr.title == "Políticas de Recursos Humanos - Nubbix"   # el H1 del archivo
    assert "Licencias y Vacaciones" in hr.text
    assert isinstance(hr.doc_hash, str) and len(hr.doc_hash) >= 12


def test_hash_es_determinista():
    from ingest.corpus import load_corpus
    a = {d.source: d.doc_hash for d in load_corpus(CORPUS_DIR)}
    b = {d.source: d.doc_hash for d in load_corpus(CORPUS_DIR)}
    assert a == b
