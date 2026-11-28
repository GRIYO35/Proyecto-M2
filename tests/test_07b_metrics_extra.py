"""Fase 7 · Tests propios: aggregate y bordes del veredicto del juez."""
import pytest


def test_aggregate_ignora_none_y_cuenta_filas():
    from evals.metrics import aggregate
    rows = [{"recall": 1.0, "hit": True, "f": None}, None, {"recall": 0.5, "hit": False, "f": 0.5}]
    out = aggregate(rows)
    assert out["recall"] == pytest.approx(0.75) and out["hit"] == 0.5 and out["f"] == 0.5 and out["n"] == 2


def test_aggregate_vacio():
    from evals.metrics import aggregate
    assert aggregate([]) == {"n": 0}
    assert aggregate([{"x": None}]) == {"x": None, "n": 1}


@pytest.mark.parametrize("verdict", [
    '{"afirmaciones":[{"texto":"a","respaldada":"sí"}]}',   # respaldada no booleana
    '{"afirmaciones":"a"}',
    "[1, 2]",
    "",
])
def test_faithfulness_no_inventa_puntaje(verdict):
    from evals.metrics import faithfulness_from_verdict
    assert faithfulness_from_verdict(verdict) is None
