"""Fase 7 · Métricas (evals/metrics.py), tal cual las define la Clase 5.

Contrato:
    normalize(text) -> str                          # minúsculas + espacios colapsados
    covers(chunk_text, piece) -> bool               # piece = lista de alternativas textuales; cubre si contiene alguna completa
    retrieval_metrics(retrieved_texts, evidence, k) -> dict(precision, recall, hit, rr) | None si evidence == []
    faithfulness_from_verdict(text) -> float | None # JSON {"afirmaciones":[{"texto":..,"respaldada":bool}]}; tolera ```json
    key_facts_score(answer, facts) -> float | None  # fracción de hechos clave presentes (normalizados); None si no hay
    citations_valid(cited_ids, retrieved_ids) -> bool
"""
import pytest

EV = [["14 días corridos de vacaciones"], ["al menos 15 días de anticipación", "15 días de anticipación"]]


def test_normalize():
    from evals.metrics import normalize
    assert normalize("  Hola\n\n  MUNDO  ") == "hola mundo"


def test_covers_con_alternativas():
    from evals.metrics import covers
    assert covers("... con 15 días de anticipación.", EV[1])
    assert not covers("... con 15 días.", EV[1])


def test_retrieval_perfecto():
    from evals.metrics import retrieval_metrics
    texts = ["Tienen 14 días corridos de vacaciones y con al menos 15 días de anticipación", "otra cosa", "nada"]
    m = retrieval_metrics(texts, EV, k=3)
    assert m["recall"] == 1.0 and m["hit"] is True and m["rr"] == 1.0
    assert m["precision"] == pytest.approx(1 / 3)          # techo estructural con 1 chunk útil y k=3


def test_retrieval_parcial_y_posicion():
    from evals.metrics import retrieval_metrics
    texts = ["ruido", "14 días corridos de vacaciones", "ruido"]
    m = retrieval_metrics(texts, EV, k=3)
    assert m["recall"] == 0.5 and m["rr"] == 0.5 and m["precision"] == pytest.approx(1 / 3)


def test_retrieval_sin_acierto():
    from evals.metrics import retrieval_metrics
    m = retrieval_metrics(["a", "b"], EV, k=3)
    assert m == {"precision": 0.0, "recall": 0.0, "hit": False, "rr": 0.0}


def test_retrieval_divide_por_k_aunque_vengan_menos():
    from evals.metrics import retrieval_metrics
    m = retrieval_metrics(["14 días corridos de vacaciones"], EV, k=4)
    assert m["precision"] == 0.25


def test_retrieval_normaliza_espacios_y_mayusculas():
    from evals.metrics import retrieval_metrics
    m = retrieval_metrics(["14  DÍAS corridos\nde vacaciones"], EV, k=1)
    assert m["hit"] is True


def test_retrieval_fuera_de_alcance_es_none():
    from evals.metrics import retrieval_metrics
    assert retrieval_metrics(["x"], [], k=3) is None


@pytest.mark.parametrize("verdict,expected", [
    ('{"afirmaciones":[{"texto":"a","respaldada":true},{"texto":"b","respaldada":false}]}', 0.5),
    ('```json\n{"afirmaciones":[{"texto":"a","respaldada":true}]}\n```', 1.0),
    ('{"afirmaciones":[]}', None),           # abstención: indefinida, no 0 ni 1
    ("esto no es json", None),               # JSON roto no se convierte en puntaje
    ('{"otra":1}', None),
])
def test_faithfulness(verdict, expected):
    from evals.metrics import faithfulness_from_verdict
    assert faithfulness_from_verdict(verdict) == expected


def test_key_facts():
    from evals.metrics import key_facts_score
    assert key_facts_score("Son $45,000 ARS por mes", ["$45,000"]) == 1.0
    assert key_facts_score("Son 10 días", ["10 días", "corridos"]) == 0.5
    assert key_facts_score("algo", []) is None


def test_citations_valid():
    from evals.metrics import citations_valid
    assert citations_valid(["a", "b"], ["a", "b", "c"])
    assert not citations_valid(["a", "z"], ["a", "b"])
    assert citations_valid([], ["a"])
