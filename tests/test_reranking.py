"""Tests du reranking, avec un faux cross-encodeur."""

from collections.abc import Sequence

import numpy as np
import pytest
from docflow.modeles import Chunk

from assistant_rag import reranking
from assistant_rag.index import ResultatRecherche


class FauxCrossEncodeur:
    """Donne 1.0 aux passages qui contiennent le mot 'bon', 0.0 aux autres."""

    def predict(self, paires: Sequence[tuple[str, str]], batch_size: int = 16) -> np.ndarray:
        return np.array([1.0 if "bon" in passage else 0.0 for _, passage in paires])


def candidat(texte: str, score: float) -> ResultatRecherche:
    chunk = Chunk(source=texte, doc_empreinte="0" * 64, position=0, texte=texte, debut=0, fin=1)
    return ResultatRecherche(chunk=chunk, score=score)


def test_reordonner_suit_le_cross_encodeur(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reranking, "charger_reranker", lambda: FauxCrossEncodeur())
    candidats = [candidat("mauvais 1", 0.9), candidat("le bon", 0.5), candidat("mauvais 2", 0.8)]

    resultats = reranking.reordonner("question", candidats)

    assert resultats[0].chunk.texte == "le bon"
    assert resultats[0].score == 1.0


def test_reordonner_sans_candidat() -> None:
    assert reranking.reordonner("question", []) == []
