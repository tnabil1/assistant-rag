"""Calcul des embeddings avec un modèle multilingue."""

from functools import cache

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

MODELE = "intfloat/multilingual-e5-small"
DIMENSION = 384

Vecteurs = NDArray[np.float32]


@cache
def charger_modele(nom: str = MODELE) -> SentenceTransformer:
    """Charge le modèle une seule fois, puis le réutilise."""
    return SentenceTransformer(nom, device="cpu")


def encoder_passages(textes: list[str]) -> Vecteurs:
    """Embeddings normalisés des passages du corpus."""
    if not textes:
        return np.zeros((0, DIMENSION), dtype=np.float32)
    modele = charger_modele()
    vecteurs = modele.encode(
        [f"passage: {t}" for t in textes],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vecteurs, dtype=np.float32)


def encoder_question(question: str) -> Vecteurs:
    """Embedding normalisé d'une question."""
    modele = charger_modele()
    vecteur = modele.encode(
        [f"query: {question}"], normalize_embeddings=True, convert_to_numpy=True
    )
    return np.asarray(vecteur[0], dtype=np.float32)
