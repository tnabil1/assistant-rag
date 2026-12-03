"""Recherche dans PostgreSQL : dense avec pgvector, lexicale avec BM25, ou hybride."""

from collections.abc import Sequence

import numpy as np
from docflow.modeles import Chunk

from assistant_rag.embeddings import encoder_question
from assistant_rag.index import K_RRF, Mode, ResultatRecherche
from assistant_rag.lexical import IndexLexical
from assistant_rag.stockage import Connexion, charger_chunks, recherche_dense

NB_CANDIDATS_FUSION = 50


def fusion_rrf_listes(
    classements: Sequence[Sequence[ResultatRecherche]], k: int = K_RRF
) -> list[ResultatRecherche]:
    """Fusionne des classements partiels : 1 / (k + rang) pour chaque classement où figure le passage."""
    scores: dict[tuple[str, int], float] = {}
    chunks: dict[tuple[str, int], Chunk] = {}
    for classement in classements:
        for rang, resultat in enumerate(classement, start=1):
            cle = (resultat.chunk.source, resultat.chunk.position)
            scores[cle] = scores.get(cle, 0.0) + 1.0 / (k + rang)
            chunks[cle] = resultat.chunk
    ordre = sorted(scores, key=lambda cle: scores[cle], reverse=True)
    return [ResultatRecherche(chunks[cle], scores[cle]) for cle in ordre]


class IndexPostgres:
    """Recherche dans la base : vecteurs dans PostgreSQL, index BM25 en mémoire."""

    def __init__(self, conn: Connexion) -> None:
        self.conn = conn
        self.chunks = charger_chunks(conn)
        if not self.chunks:
            raise ValueError("La base est vide : lancez d'abord « assistant-rag indexer ».")
        self.lexical = IndexLexical([c.texte for c in self.chunks])

    def rechercher(
        self, question: str, k: int = 3, mode: Mode = Mode.HYBRIDE
    ) -> list[ResultatRecherche]:
        """Les k chunks les mieux classés pour la question, selon le mode choisi."""
        if mode is Mode.DENSE:
            return self._dense(question, k)
        if mode is Mode.LEXICAL:
            return self._lexical(question, k)
        n = max(k, NB_CANDIDATS_FUSION)
        return fusion_rrf_listes([self._dense(question, n), self._lexical(question, n)])[:k]

    def _dense(self, question: str, k: int) -> list[ResultatRecherche]:
        return [
            ResultatRecherche(chunk, score)
            for chunk, score in recherche_dense(self.conn, encoder_question(question), k)
        ]

    def _lexical(self, question: str, k: int) -> list[ResultatRecherche]:
        scores = self.lexical.scores(question)
        meilleurs = np.argsort(-scores, kind="stable")[:k]
        return [ResultatRecherche(self.chunks[i], float(scores[i])) for i in meilleurs]
