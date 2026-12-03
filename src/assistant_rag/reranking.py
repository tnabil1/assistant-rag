"""Reranking des candidats avec un cross-encodeur multilingue."""

from collections.abc import Sequence
from functools import cache

import numpy as np
from sentence_transformers import CrossEncoder

from assistant_rag.index import Mode, Recherchable, ResultatRecherche

MODELE_RERANKER = "BAAI/bge-reranker-v2-m3"


@cache
def charger_reranker(nom: str = MODELE_RERANKER) -> CrossEncoder:
    """Charge le cross-encodeur une seule fois."""
    modele: CrossEncoder = CrossEncoder(nom, max_length=512, device="cpu")
    return modele


def reordonner(question: str, candidats: Sequence[ResultatRecherche]) -> list[ResultatRecherche]:
    """Note chaque paire (question, passage) et trie les candidats du plus au moins pertinent."""
    if not candidats:
        return []
    modele = charger_reranker()
    paires = [(question, c.chunk.texte) for c in candidats]
    scores = np.asarray(modele.predict(paires, batch_size=16), dtype=np.float64)
    ordre = np.argsort(-scores, kind="stable")
    return [ResultatRecherche(candidats[i].chunk, float(scores[i])) for i in ordre]


def rechercher_et_reordonner(
    index: Recherchable,
    question: str,
    k: int = 3,
    mode: Mode = Mode.HYBRIDE,
    nb_candidats: int = 20,
) -> list[ResultatRecherche]:
    """Recherche large avec l'index, puis tri fin des candidats par le cross-encodeur."""
    candidats = index.rechercher(question, k=nb_candidats, mode=mode)
    return reordonner(question, candidats)[:k]
