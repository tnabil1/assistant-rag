"""Recherche lexicale BM25, avec une normalisation adaptée au français, à l'arabe et à l'anglais."""

import re
import unicodedata

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

MOT = re.compile(r"\w+")
VARIANTES_ARABES = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ـ": None})


def tokeniser(texte: str) -> list[str]:
    """Découpe un texte en mots normalisés : minuscules, sans accents ni diacritiques."""
    texte = unicodedata.normalize("NFD", texte.casefold())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    texte = texte.translate(VARIANTES_ARABES)
    return MOT.findall(texte)


class IndexLexical:
    """Index BM25 sur une liste de passages."""

    def __init__(self, textes: list[str]) -> None:
        self._bm25 = BM25Okapi([tokeniser(t) for t in textes])

    def scores(self, question: str) -> NDArray[np.float64]:
        """Le score BM25 de chaque passage pour la question."""
        return np.asarray(self._bm25.get_scores(tokeniser(question)), dtype=np.float64)
