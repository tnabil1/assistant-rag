"""Détection simple de la langue d'un texte court : arabe, français ou anglais."""

import re

from assistant_rag.lexical import tokeniser

LETTRE_ARABE = re.compile(r"[\u0600-\u06FF]")
MOTS_FR = frozenset(
    {
        "le",
        "la",
        "les",
        "de",
        "des",
        "du",
        "est",
        "vous",
        "et",
        "pour",
        "une",
        "sont",
        "votre",
        "je",
        "mon",
        "ma",
        "mes",
        "que",
        "quel",
        "quelle",
        "comment",
        "combien",
        "puis",
        "ce",
    }
)
MOTS_EN = frozenset(
    {
        "the",
        "is",
        "you",
        "to",
        "and",
        "of",
        "are",
        "for",
        "your",
        "can",
        "we",
        "do",
        "does",
        "how",
        "what",
        "who",
        "have",
        "much",
    }
)


def detecter_langue(texte: str) -> str:
    """La langue probable d'un texte : 'ar', 'fr' ou 'en' ('?' s'il n'y a aucune lettre)."""
    nb_lettres = sum(1 for c in texte if c.isalpha())
    if nb_lettres == 0:
        return "?"
    if len(LETTRE_ARABE.findall(texte)) / nb_lettres > 0.5:
        return "ar"
    mots = set(tokeniser(texte))
    return "fr" if len(mots & MOTS_FR) >= len(mots & MOTS_EN) else "en"
