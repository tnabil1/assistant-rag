"""Tests de l'évaluation de la génération, avec un faux index et un faux LLM."""

from collections.abc import Sequence
from pathlib import Path

from docflow.modeles import Chunk

from assistant_rag.eval_generation import (
    CasGeneration,
    charger_cas,
    contient,
    detecter_langue,
    evaluer_cas,
    normaliser,
)
from assistant_rag.generation import Message
from assistant_rag.index import Mode, ResultatRecherche


class FauxIndex:
    def rechercher(
        self, question: str, k: int = 3, mode: Mode = Mode.DENSE
    ) -> list[ResultatRecherche]:
        chunk = Chunk(source="a.md", doc_empreinte="0" * 64, position=0, texte="t", debut=0, fin=1)
        return [ResultatRecherche(chunk=chunk, score=1.0)]


class FauxGenerateur:
    def __init__(self, reponse: str) -> None:
        self.reponse = reponse

    def generer(self, messages: Sequence[Message]) -> str:
        return self.reponse


def evaluer(cas: CasGeneration, reponse: str) -> bool:
    resultat = evaluer_cas(FauxIndex(), cas, FauxGenerateur(reponse), reranker=False)
    return resultat.correcte


def test_contient_compare_par_prefixe_apres_normalisation() -> None:
    texte = normaliser("Livraison en ٤٨ heures, remboursés sous 7 jours.")
    assert contient(texte, "48")
    assert contient(texte, "Rembours")
    assert not contient(texte, "14")


def test_detecter_langue() -> None:
    assert detecter_langue("La livraison est gratuite pour vous.") == "fr"
    assert detecter_langue("The delivery is free for you.") == "en"
    assert detecter_langue("التوصيل مجاني ابتداءً من 300 درهم.") == "ar"


def test_reponse_correcte_et_citee() -> None:
    cas = CasGeneration("g", "fr", "Délai ?", (("48",),), (), False)
    resultat = evaluer_cas(
        FauxIndex(), cas, FauxGenerateur("La livraison prend 48 heures [1]."), reranker=False
    )
    assert resultat.correcte
    assert resultat.cite
    assert resultat.langue_ok


def test_un_fait_interdit_rend_la_reponse_fausse() -> None:
    cas = CasGeneration("g", "ar", "?", (("لا",),), ("نعم",), False)
    assert not evaluer(cas, "نعم، يمكنك إرجاع المنتج.")


def test_refus_attendu() -> None:
    cas = CasGeneration("g", "fr", "Vendez-vous des téléphones ?", (), (), True)
    assert evaluer(cas, "Nous ne vendons pas de téléphones, contactez le service client.")
    assert not evaluer(cas, "Oui, nous avons de nombreux modèles.")


def test_charger_cas(tmp_path: Path) -> None:
    fichier = tmp_path / "g.jsonl"
    fichier.write_text(
        '{"id": "g1", "langue": "fr", "question": "Q ?", "faits": [["a", "b"], ["c"]]}\n'
        '{"id": "g2", "langue": "en", "question": "Q?", "refus": true}\n',
        encoding="utf-8",
    )
    cas = charger_cas(fichier)
    assert cas[0].faits == (("a", "b"), ("c",))
    assert cas[1].refus


def test_contient_accepte_la_conjonction_arabe_collee() -> None:
    texte = normaliser("مكون من اللوز المحمص والعسل.")
    assert contient(texte, "العسل")
    assert contient(texte, "اللوز")
