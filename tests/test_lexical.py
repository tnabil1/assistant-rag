"""Tests de la recherche lexicale et de la fusion RRF."""

import numpy as np

from assistant_rag.index import fusion_rrf
from assistant_rag.lexical import IndexLexical, tokeniser


def test_tokeniser_normalise_casse_et_accents() -> None:
    assert tokeniser("Délai de LIVRAISON !") == ["delai", "de", "livraison"]


def test_tokeniser_normalise_l_arabe() -> None:
    assert tokeniser("مُحَمَّد أحمد") == ["محمد", "احمد"]


def test_index_lexical_classe_selon_les_mots() -> None:
    index = IndexLexical(["livraison gratuite", "retour produit", "paiement par carte"])
    scores = index.scores("Carte bancaire")
    assert int(np.argmax(scores)) == 2


def test_fusion_rrf_favorise_l_accord_des_classements() -> None:
    dense = np.array([0.9, 0.5, 0.1])
    lexical = np.array([0.1, 0.9, 0.5])
    fusion = fusion_rrf([dense, lexical])
    assert list(np.argsort(-fusion)) == [1, 0, 2]
