"""Index en mémoire : recherche dense, lexicale ou hybride."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
from docflow.modeles import Chunk
from docflow.pipeline import traiter_dossier
from numpy.typing import NDArray

from assistant_rag.embeddings import Vecteurs, encoder_passages, encoder_question
from assistant_rag.lexical import IndexLexical

K_RRF = 60


class Mode(StrEnum):
    """Les modes de recherche disponibles."""

    DENSE = "dense"
    LEXICAL = "lexical"
    HYBRIDE = "hybride"


@dataclass(frozen=True, slots=True)
class ResultatRecherche:
    """Un passage retrouvé et son score."""

    chunk: Chunk
    score: float


class Recherchable(Protocol):
    """Tout objet capable de chercher des passages pour une question."""

    def rechercher(
        self, question: str, k: int = 3, mode: Mode = Mode.DENSE
    ) -> list[ResultatRecherche]: ...


def fusion_rrf(listes_scores: Sequence[NDArray[Any]], k: int = K_RRF) -> NDArray[np.float64]:
    """Fusionne plusieurs classements complets par Reciprocal Rank Fusion."""
    total = np.zeros(len(listes_scores[0]), dtype=np.float64)
    for scores in listes_scores:
        rangs = np.empty(len(scores), dtype=np.int64)
        rangs[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        total += 1.0 / (k + rangs)
    return total


class IndexMemoire:
    """Garde les chunks, leurs vecteurs et un index BM25 en mémoire."""

    def __init__(self, chunks: list[Chunk], vecteurs: Vecteurs) -> None:
        if len(chunks) != len(vecteurs):
            raise ValueError("Il faut exactement un vecteur par chunk.")
        if not chunks:
            raise ValueError("L'index ne peut pas être vide.")
        self.chunks = chunks
        self.vecteurs = vecteurs
        self.lexical = IndexLexical([c.texte for c in chunks])

    @classmethod
    def depuis_dossier(cls, dossier: Path, taille: int = 120, chevauchement: int = 20) -> Self:
        """Lit, nettoie et découpe le dossier avec docflow, puis calcule les embeddings."""
        chunks = [
            chunk
            for resultat in traiter_dossier(dossier, taille=taille, chevauchement=chevauchement)
            for chunk in resultat.chunks
        ]
        vecteurs = encoder_passages([c.texte for c in chunks])
        return cls(chunks, vecteurs)

    def rechercher(
        self, question: str, k: int = 3, mode: Mode = Mode.DENSE
    ) -> list[ResultatRecherche]:
        """Les k chunks les mieux classés pour la question, selon le mode choisi."""
        scores: NDArray[Any]
        if mode is Mode.DENSE:
            scores = self._scores_dense(question)
        elif mode is Mode.LEXICAL:
            scores = self.lexical.scores(question)
        else:
            scores = fusion_rrf([self._scores_dense(question), self.lexical.scores(question)])
        meilleurs = np.argsort(-scores, kind="stable")[:k]
        return [ResultatRecherche(self.chunks[i], float(scores[i])) for i in meilleurs]

    def _scores_dense(self, question: str) -> NDArray[np.float32]:
        return self.vecteurs @ encoder_question(question)
