"""Évaluation de la recherche sur un jeu de questions de référence."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from assistant_rag.index import IndexMemoire, Mode, ResultatRecherche
from assistant_rag.reranking import rechercher_et_reordonner


@dataclass(frozen=True, slots=True)
class Question:
    """Une question de référence et les documents qui devraient être retrouvés."""

    identifiant: str
    texte: str
    langue: str
    pertinents: frozenset[str]


@dataclass(frozen=True, slots=True)
class ResultatQuestion:
    """Le classement obtenu pour une question, et ses métriques."""

    question: Question
    classement: list[str]
    hit: float
    recall: float
    rr: float


def charger_questions(chemin: Path) -> list[Question]:
    """Lit un fichier JSONL de questions de référence."""
    questions: list[Question] = []
    for numero, ligne in enumerate(chemin.read_text(encoding="utf-8").splitlines(), start=1):
        if not ligne.strip():
            continue
        try:
            donnees = json.loads(ligne)
            question = Question(
                identifiant=donnees["id"],
                texte=donnees["question"],
                langue=donnees["langue"],
                pertinents=frozenset(donnees["pertinents"]),
            )
        except json.JSONDecodeError as erreur:
            raise ValueError(f"{chemin}, ligne {numero} : JSON invalide") from erreur
        except KeyError as erreur:
            raise ValueError(f"{chemin}, ligne {numero} : champ manquant {erreur}") from erreur
        questions.append(question)
    return questions


def classer_documents(resultats: Sequence[ResultatRecherche]) -> list[str]:
    """Transforme un classement de chunks en classement de documents, sans doublons."""
    return list(dict.fromkeys(r.chunk.source for r in resultats))


def hit_at_k(classement: Sequence[str], pertinents: frozenset[str], k: int) -> float:
    return 1.0 if any(source in pertinents for source in classement[:k]) else 0.0


def recall_at_k(classement: Sequence[str], pertinents: frozenset[str], k: int) -> float:
    return len(set(classement[:k]) & pertinents) / len(pertinents)


def reciprocal_rank(classement: Sequence[str], pertinents: frozenset[str]) -> float:
    for rang, source in enumerate(classement, start=1):
        if source in pertinents:
            return 1.0 / rang
    return 0.0


def evaluer(
    index: IndexMemoire,
    questions: Sequence[Question],
    k: int = 3,
    profondeur: int = 20,
    mode: Mode = Mode.DENSE,
    reranker: bool = False,
) -> list[ResultatQuestion]:
    """Pose chaque question à l'index et calcule ses métriques."""
    resultats: list[ResultatQuestion] = []
    for q in questions:
        if reranker:
            trouves = rechercher_et_reordonner(
                index, q.texte, k=profondeur, mode=mode, nb_candidats=profondeur
            )
        else:
            trouves = index.rechercher(q.texte, k=profondeur, mode=mode)
        classement = classer_documents(trouves)
        resultats.append(
            ResultatQuestion(
                question=q,
                classement=classement,
                hit=hit_at_k(classement, q.pertinents, k),
                recall=recall_at_k(classement, q.pertinents, k),
                rr=reciprocal_rank(classement, q.pertinents),
            )
        )
    return resultats


def moyennes(resultats: Sequence[ResultatQuestion]) -> tuple[float, float, float]:
    """Moyennes de hit@k, recall@k et MRR."""
    if not resultats:
        return 0.0, 0.0, 0.0
    n = len(resultats)
    return (
        sum(r.hit for r in resultats) / n,
        sum(r.recall for r in resultats) / n,
        sum(r.rr for r in resultats) / n,
    )
