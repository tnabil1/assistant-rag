"""Tests de la fusion RRF sur des classements partiels."""

from docflow.modeles import Chunk

from assistant_rag.index import ResultatRecherche
from assistant_rag.recherche import fusion_rrf_listes


def resultat(source: str) -> ResultatRecherche:
    chunk = Chunk(source=source, doc_empreinte="0" * 64, position=0, texte=source, debut=0, fin=1)
    return ResultatRecherche(chunk=chunk, score=0.0)


def test_fusion_rrf_listes() -> None:
    dense = [resultat("a"), resultat("b"), resultat("c")]
    lexical = [resultat("b"), resultat("d")]

    fusion = fusion_rrf_listes([dense, lexical])

    assert [r.chunk.source for r in fusion] == ["b", "a", "d", "c"]
