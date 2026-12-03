"""Évaluation des réponses générées : faits attendus, citations, langue et refus."""

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from assistant_rag.generation import Generateur, repondre
from assistant_rag.index import Mode, Recherchable
from assistant_rag.lexical import tokeniser

CHIFFRES_ARABES = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
LETTRE_ARABE = re.compile(r"[\u0600-\u06FF]")
PREFIXES_ARABES = ("", "و")
MOTS_FR = frozenset(
    {"le", "la", "les", "de", "des", "du", "est", "vous", "et", "pour", "une", "sont", "votre"}
)
MOTS_EN = frozenset({"the", "is", "you", "to", "and", "of", "are", "for", "your", "can", "we"})
MARQUEURS_REFUS = frozenset(
    {
        "pas", "aucun", "aucune", "contacter", "contactez",
        "not", "no", "sorry", "unfortunately", "contact",
        "لا", "ليس", "لسنا", "لست", "غير", "عذرا", "اسف", "للاسف",
    }
)


@dataclass(frozen=True, slots=True)
class CasGeneration:
    """Une question, les faits que la réponse doit contenir, ou l'attente d'un refus."""

    identifiant: str
    langue: str
    question: str
    faits: tuple[tuple[str, ...], ...]
    interdits: tuple[str, ...]
    refus: bool


@dataclass(frozen=True, slots=True)
class ResultatGeneration:
    """La réponse obtenue pour un cas, et ce qu'on en a vérifié."""

    cas: CasGeneration
    reponse: str
    faits_trouves: int
    interdit_present: bool
    cite: bool
    citations_invalides: int
    langue: str
    refus_detecte: bool
    duree: float

    @property
    def correcte(self) -> bool:
        if self.cas.refus:
            return self.refus_detecte
        return self.faits_trouves == len(self.cas.faits) and not self.interdit_present

    @property
    def langue_ok(self) -> bool:
        return self.langue == self.cas.langue


@dataclass(frozen=True, slots=True)
class Synthese:
    """Les taux moyens sur un groupe de résultats."""

    n: int
    exactitude: float
    citations: float
    langue: float
    duree_moyenne: float


def normaliser(texte: str) -> str:
    """Le texte réduit à ses mots normalisés, entourés d'espaces, pour la comparaison."""
    return " " + " ".join(tokeniser(texte.translate(CHIFFRES_ARABES))) + " "


def contient(texte_normalise: str, fait: str) -> bool:
    """Vrai si un mot du texte commence par le fait, éventuellement précédé du « و » arabe."""
    fait_normalise = normaliser(fait).strip()
    return any(f" {prefixe}{fait_normalise}" in texte_normalise for prefixe in PREFIXES_ARABES)


def detecter_langue(texte: str) -> str:
    """La langue probable d'une réponse : 'ar', 'fr' ou 'en'."""
    nb_lettres = sum(1 for c in texte if c.isalpha())
    if nb_lettres == 0:
        return "?"
    if len(LETTRE_ARABE.findall(texte)) / nb_lettres > 0.5:
        return "ar"
    mots = set(tokeniser(texte))
    return "fr" if len(mots & MOTS_FR) >= len(mots & MOTS_EN) else "en"


def charger_cas(chemin: Path) -> list[CasGeneration]:
    """Lit un fichier JSONL de cas d'évaluation de la génération."""
    cas: list[CasGeneration] = []
    for numero, ligne in enumerate(chemin.read_text(encoding="utf-8").splitlines(), start=1):
        if not ligne.strip():
            continue
        try:
            donnees = json.loads(ligne)
            cas.append(
                CasGeneration(
                    identifiant=donnees["id"],
                    langue=donnees["langue"],
                    question=donnees["question"],
                    faits=tuple(tuple(variantes) for variantes in donnees.get("faits", [])),
                    interdits=tuple(donnees.get("interdits", [])),
                    refus=bool(donnees.get("refus", False)),
                )
            )
        except json.JSONDecodeError as erreur:
            raise ValueError(f"{chemin}, ligne {numero} : JSON invalide") from erreur
        except KeyError as erreur:
            raise ValueError(f"{chemin}, ligne {numero} : champ manquant {erreur}") from erreur
    return cas


def evaluer_cas(
    index: Recherchable,
    cas: CasGeneration,
    generateur: Generateur,
    k: int = 3,
    mode: Mode = Mode.HYBRIDE,
    reranker: bool = True,
) -> ResultatGeneration:
    """Génère la réponse à un cas et vérifie faits, citations, langue et refus."""
    debut = time.perf_counter()
    reponse = repondre(index, cas.question, generateur, k=k, mode=mode, reranker=reranker)
    duree = time.perf_counter() - debut

    texte = normaliser(reponse.texte)
    return ResultatGeneration(
        cas=cas,
        reponse=reponse.texte,
        faits_trouves=sum(
            1 for variantes in cas.faits if any(contient(texte, v) for v in variantes)
        ),
        interdit_present=any(contient(texte, interdit) for interdit in cas.interdits),
        cite=bool(reponse.citations),
        citations_invalides=len(reponse.citations_invalides),
        langue=detecter_langue(reponse.texte),
        refus_detecte=bool(set(tokeniser(reponse.texte)) & MARQUEURS_REFUS),
        duree=duree,
    )


def synthetiser(resultats: Sequence[ResultatGeneration]) -> Synthese:
    """Taux d'exactitude, de citation (hors refus) et de bonne langue, et durée moyenne."""
    n = len(resultats)
    if n == 0:
        return Synthese(n=0, exactitude=0.0, citations=0.0, langue=0.0, duree_moyenne=0.0)
    a_citer = [r for r in resultats if not r.cas.refus]
    return Synthese(
        n=n,
        exactitude=sum(r.correcte for r in resultats) / n,
        citations=sum(r.cite for r in a_citer) / len(a_citer) if a_citer else 0.0,
        langue=sum(r.langue_ok for r in resultats) / n,
        duree_moyenne=sum(r.duree for r in resultats) / n,
    )