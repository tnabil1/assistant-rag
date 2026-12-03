"""Tests d'intégration du stockage PostgreSQL (base biolia_test)."""

import os
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest
from docflow.modeles import Chunk, Document, calculer_empreinte

from assistant_rag.embeddings import DIMENSION, Vecteurs
from assistant_rag.stockage import (
    Connexion,
    charger_chunks,
    connecter,
    enregistrer,
    recherche_dense,
    supprimer_absents,
    version_en_base,
)

DSN_TEST = os.environ.get(
    "ASSISTANT_DSN_TEST", "postgresql://biolia:biolia@localhost:5432/biolia_test"
)

pytestmark = pytest.mark.postgres


@pytest.fixture
def conn() -> Iterator[Connexion]:
    try:
        connexion = connecter(DSN_TEST)
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("PostgreSQL n'est pas disponible : lancez « docker compose up -d ».")
    connexion.execute("TRUNCATE documents CASCADE")
    yield connexion
    connexion.close()


def vecteur(i: int) -> Vecteurs:
    v = np.zeros(DIMENSION, dtype=np.float32)
    v[i] = 1.0
    return v


def document(source: str, texte: str) -> Document:
    return Document(
        source=source,
        texte=texte,
        format="md",
        taille_octets=len(texte),
        empreinte=calculer_empreinte(texte),
    )


def chunk(source: str, position: int, texte: str) -> Chunk:
    return Chunk(
        source=source,
        doc_empreinte="0" * 64,
        position=position,
        texte=texte,
        debut=0,
        fin=len(texte),
    )


def test_enregistrer_puis_relire(conn: Connexion) -> None:
    doc = document("a.md", "un deux")
    chunks = [chunk("a.md", 0, "un"), chunk("a.md", 1, "deux")]
    enregistrer(conn, doc, chunks, np.stack([vecteur(0), vecteur(1)]), version="v1")

    assert version_en_base(conn, "a.md") == "v1"
    assert [c.texte for c in charger_chunks(conn)] == ["un", "deux"]


def test_reenregistrer_remplace_les_anciens_chunks(conn: Connexion) -> None:
    doc = document("a.md", "un deux")
    enregistrer(
        conn,
        doc,
        [chunk("a.md", 0, "un"), chunk("a.md", 1, "deux")],
        np.stack([vecteur(0), vecteur(1)]),
        version="v1",
    )
    enregistrer(conn, doc, [chunk("a.md", 0, "nouveau")], np.stack([vecteur(2)]), version="v2")

    assert version_en_base(conn, "a.md") == "v2"
    assert [c.texte for c in charger_chunks(conn)] == ["nouveau"]


def test_recherche_dense_classe_par_similarite(conn: Connexion) -> None:
    enregistrer(conn, document("a.md", "a"), [chunk("a.md", 0, "a")], np.stack([vecteur(0)]), "v")
    enregistrer(conn, document("b.md", "b"), [chunk("b.md", 0, "b")], np.stack([vecteur(1)]), "v")

    resultats = recherche_dense(conn, vecteur(1), k=2)

    assert resultats[0][0].source == "b.md"
    assert resultats[0][1] == pytest.approx(1.0)


def test_supprimer_absents(conn: Connexion) -> None:
    enregistrer(conn, document("a.md", "a"), [chunk("a.md", 0, "a")], np.stack([vecteur(0)]), "v")
    enregistrer(conn, document("b.md", "b"), [chunk("b.md", 0, "b")], np.stack([vecteur(1)]), "v")

    assert supprimer_absents(conn, {"a.md"}) == 1
    assert [c.source for c in charger_chunks(conn)] == ["a.md"]
