"""Tests des métriques d'évaluation, sur des exemples calculés à la main."""

from pathlib import Path

import pytest
from docflow.modeles import Chunk

from assistant_rag.evaluation import (
    Question,
    ResultatQuestion,
    charger_questions,
    classer_documents,
    hit_at_k,
    moyennes,
    recall_at_k,
    reciprocal_rank,
)
from assistant_rag.index import ResultatRecherche

CLASSEMENT = ["a", "b", "c", "d"]
PERTINENTS = frozenset({"c", "x"})


def test_hit_at_k() -> None:
    assert hit_at_k(CLASSEMENT, PERTINENTS, k=2) == 0.0
    assert hit_at_k(CLASSEMENT, PERTINENTS, k=3) == 1.0


def test_recall_at_k() -> None:
    assert recall_at_k(CLASSEMENT, PERTINENTS, k=3) == pytest.approx(0.5)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(CLASSEMENT, PERTINENTS) == pytest.approx(1 / 3)
    assert reciprocal_rank(CLASSEMENT, frozenset({"z"})) == 0.0


def test_classer_documents_supprime_les_doublons_en_gardant_l_ordre() -> None:
    def resultat(source: str) -> ResultatRecherche:
        chunk = Chunk(source=source, doc_empreinte="0" * 64, position=0, texte="t", debut=0, fin=1)
        return ResultatRecherche(chunk=chunk, score=0.5)

    resultats = [resultat("b"), resultat("a"), resultat("b"), resultat("c")]
    assert classer_documents(resultats) == ["b", "a", "c"]


def test_moyennes() -> None:
    q = Question(identifiant="q", texte="t", langue="fr", pertinents=frozenset({"a"}))
    resultats = [
        ResultatQuestion(question=q, classement=[], hit=1.0, recall=1.0, rr=1.0),
        ResultatQuestion(question=q, classement=[], hit=0.0, recall=0.0, rr=0.5),
    ]
    assert moyennes(resultats) == pytest.approx((0.5, 0.5, 0.75))
    assert moyennes([]) == (0.0, 0.0, 0.0)


def test_charger_questions(tmp_path: Path) -> None:
    fichier = tmp_path / "q.jsonl"
    fichier.write_text(
        '{"id": "q1", "langue": "fr", "question": "Délai ?", "pertinents": ["a.md"]}\n\n',
        encoding="utf-8",
    )
    questions = charger_questions(fichier)
    assert len(questions) == 1
    assert questions[0].pertinents == frozenset({"a.md"})


def test_charger_questions_signale_la_ligne_invalide(tmp_path: Path) -> None:
    fichier = tmp_path / "q.jsonl"
    fichier.write_text(
        '{"id": "q1", "langue": "fr", "question": "Délai ?", "pertinents": ["a.md"]}\n'
        "{pas du json}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ligne 2"):
        charger_questions(fichier)


def test_charger_questions_signale_un_champ_manquant(tmp_path: Path) -> None:
    fichier = tmp_path / "q.jsonl"
    fichier.write_text('{"id": "q1", "langue": "fr"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="champ manquant"):
        charger_questions(fichier)
