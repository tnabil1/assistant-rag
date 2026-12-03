"""Tests de la génération, avec un faux index et un faux LLM."""

from collections.abc import Sequence

from assistant_rag.generation import (
    Message,
    construire_messages,
    extraire_citations,
    repondre,
)
from docflow.modeles import Chunk

from assistant_rag.index import Mode, ResultatRecherche


def passage(source: str, texte: str) -> ResultatRecherche:
    chunk = Chunk(source=source, doc_empreinte="0" * 64, position=0, texte=texte, debut=0, fin=1)
    return ResultatRecherche(chunk=chunk, score=1.0)


class FauxIndex:
    def rechercher(
        self, question: str, k: int = 3, mode: Mode = Mode.DENSE
    ) -> list[ResultatRecherche]:
        return [passage("a.md", "Livraison en 48 h."), passage("b.md", "Retour sous 14 jours.")]


class FauxGenerateur:
    def __init__(self) -> None:
        self.messages_recus: list[Message] = []

    def generer(self, messages: Sequence[Message]) -> str:
        self.messages_recus = list(messages)
        return "Vous avez 14 jours pour retourner un produit [2]."


def test_construire_messages_numerote_les_passages() -> None:
    messages = construire_messages(
        "Délai ?", [passage("a.md", "48 h"), passage("b.md", "14 jours")]
    )

    assert messages[0]["role"] == "system"
    contenu = messages[1]["content"]
    assert "[1] (source : a.md)" in contenu
    assert "[2] (source : b.md)" in contenu
    assert contenu.endswith("Question : Délai ?")


def test_extraire_citations_separe_valides_et_inventees() -> None:
    valides, invalides = extraire_citations("Oui [1]. Gratuit [1][3]. Voir aussi [7].", 3)

    assert valides == [1, 3]
    assert invalides == [7]


def test_repondre_enchaine_recherche_generation_et_citations() -> None:
    generateur = FauxGenerateur()

    reponse = repondre(FauxIndex(), "Retour ?", generateur, reranker=False)

    assert reponse.citations == [2]
    assert reponse.citations_invalides == []
    assert len(reponse.passages) == 2
    assert "Retour sous 14 jours." in generateur.messages_recus[1]["content"]
