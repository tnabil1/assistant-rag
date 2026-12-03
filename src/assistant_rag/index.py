"""Index vectoriel en mémoire, construit à partir des chunks de docflow."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from docflow.modeles import Chunk
from docflow.pipeline import traiter_dossier

from assistant_rag.embeddings import Vecteurs, encoder_passages, encoder_question


@dataclass(frozen=True, slots=True)
class ResultatRecherche:
    """Un passage retrouvé et son score de similarité."""

    chunk: Chunk
    score: float


class IndexMemoire:
    """Garde les chunks et leurs vecteurs, et cherche les plus proches d'une question."""

    def __init__(self, chunks: list[Chunk], vecteurs: Vecteurs) -> None:
        if len(chunks) != len(vecteurs):
            raise ValueError("Il faut exactement un vecteur par chunk.")
        self.chunks = chunks
        self.vecteurs = vecteurs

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

    def rechercher(self, question: str, k: int = 3) -> list[ResultatRecherche]:
        """Les k chunks les plus proches de la question, du plus au moins similaire."""
        q = encoder_question(question)
        scores = self.vecteurs @ q
        meilleurs = np.argsort(-scores)[:k]
        return [ResultatRecherche(self.chunks[i], float(scores[i])) for i in meilleurs]
