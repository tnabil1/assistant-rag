"""Tests de l'index en mémoire, avec des vecteurs fabriqués à la main."""

import numpy as np
import pytest
from docflow.modeles import Chunk

from assistant_rag import index as module_index
from assistant_rag.index import IndexMemoire


def fabriquer_chunk(source: str) -> Chunk:
    return Chunk(
        source=source, doc_empreinte="0" * 64, position=0, texte=source, debut=0, fin=len(source)
    )


def test_rechercher_classe_par_similarite(monkeypatch: pytest.MonkeyPatch) -> None:
    vecteurs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    index = IndexMemoire(
        [fabriquer_chunk("a"), fabriquer_chunk("b"), fabriquer_chunk("c")], vecteurs
    )

    def fausse_question(question: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(module_index, "encoder_question", fausse_question)

    resultats = index.rechercher("peu importe", k=2)

    assert [r.chunk.source for r in resultats] == ["a", "c"]
    assert resultats[0].score == pytest.approx(1.0)


def test_il_faut_un_vecteur_par_chunk() -> None:
    with pytest.raises(ValueError):
        IndexMemoire([fabriquer_chunk("a")], np.zeros((2, 2), dtype=np.float32))
