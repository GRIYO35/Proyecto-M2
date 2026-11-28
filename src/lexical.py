"""Búsqueda léxica BM25 sobre los chunks del índice (en memoria, se arma al consultar).

Complementa a la vectorial en lo que los embeddings hacen mal: términos exactos poco
frecuentes (ExpenseHub, #people-avisos, CISO, montos, siglas).
"""

import re
import unicodedata

from rank_bm25 import BM25Okapi

BM25_K1 = 1.5
BM25_B = 0.75

# Stopwords en español, ya sin tildes (se comparan después de normalizar).
# A propósito NO incluye siglas cortas de dominio (vp, mfa, aws, gcp, cfo, it, usd…).
STOPWORDS = frozenset(
    """
    a al algo algun alguna algunas alguno algunos ante antes aqui asi aun cada como con contra cual cuales
    cuando de del desde donde durante e el ella ellas ellos en entre era es esa esas ese eso esos esta estan
    estar estas este esto estos fue fueron ha han hasta hay la las le les lo los mas me mi mis mucho muy
    nada ni no nos o os otra otras otro otros para pero poco por porque que quien se sea segun ser si sido
    sin sobre son su sus tambien tan te tener tengo tiene tienen todo todos tu tus u un una unas uno unos
    usted ustedes y ya yo puedo puede pueden debo debe deben hacer hago cual cuanto cuanta cuantos cuantas
    """.split()
)


def _strip_accents(text: str) -> str:
    """Quita tildes y diéresis (ñ -> n incluida)."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _stemmer():
    """Stemmer Snowball en español; se importa sólo si se pide stemming (dependencia opcional)."""
    global _STEMMER
    if _STEMMER is None:
        try:
            import snowballstemmer
        except ImportError as e:
            raise RuntimeError("stem=True requiere snowballstemmer: pip install snowballstemmer") from e
        _STEMMER = snowballstemmer.stemmer("spanish")
    return _STEMMER


_STEMMER = None


def tokenize(text: str, stem: bool = False) -> list[str]:
    """Normaliza y parte un texto para BM25.

    Minúsculas, sin tildes, split por todo lo que no sea alfanumérico y sin stopwords.
    Con `stem=True` (experimento descartado, ver README §6) además reduce cada token a su raíz
    ("enfermo"/"enfermedad" -> "enferm"); los tokens con dígitos no se tocan.

    Args:
        text: texto de un chunk o de una consulta.
        stem: aplicar stemming Snowball en español.

    Returns:
        Tokens en orden (puede tener repetidos: BM25 usa la frecuencia).
    """
    tokens = [t for t in re.split(r"[^a-z0-9]+", _strip_accents(text.lower())) if t and t not in STOPWORDS]
    if not stem:
        return tokens
    s = _stemmer()
    return [t if any(c.isdigit() for c in t) else s.stemWord(t) for t in tokens]


class BM25Index:
    """Índice BM25Okapi (k1=1.5, b=0.75) sobre una lista de chunks."""

    def __init__(self, records: list[dict], stem: bool = False):
        """Args:
        records: dicts con al menos chunk_id y content (lo que da VectorStore.get_all()).
        stem: tokenizar con stemming (chunks y consultas por igual).

        Raises:
            ValueError: si no hay registros.
        """
        if not records:
            raise ValueError("BM25Index necesita al menos un chunk")
        self.ids = [r["chunk_id"] for r in records]
        self.stem = stem
        self._bm25 = BM25Okapi([tokenize(r["content"], stem) for r in records], k1=BM25_K1, b=BM25_B)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Los `k` chunks con mayor puntaje BM25.

        Args:
            query: consulta en lenguaje natural.
            k: máximo de resultados.

        Returns:
            Lista de (chunk_id, score) de mayor a menor, sólo con score > 0
            (un chunk que no comparte términos con la consulta no aparece).
        """
        tokens = tokenize(query, self.stem)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self.ids, (float(s) for s in scores)), key=lambda x: (-x[1], x[0]))
        return [(cid, s) for cid, s in ranked if s > 0][:k]
