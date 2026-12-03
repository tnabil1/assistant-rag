"""Stockage des documents, des chunks et de leurs embeddings dans PostgreSQL avec pgvector."""

import os
from collections.abc import Sequence

import psycopg
from docflow.modeles import Chunk, Document
from pgvector.psycopg import register_vector
from psycopg.rows import TupleRow

from assistant_rag.embeddings import DIMENSION, Vecteurs

DSN_PAR_DEFAUT = "postgresql://biolia:biolia@localhost:5432/biolia"

Connexion = psycopg.Connection[TupleRow]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS documents (
    source     TEXT PRIMARY KEY,
    version    TEXT NOT NULL,
    indexe_le  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    source         TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
    position       INTEGER NOT NULL,
    doc_empreinte  TEXT NOT NULL,
    texte          TEXT NOT NULL,
    debut          INTEGER NOT NULL,
    fin            INTEGER NOT NULL,
    embedding      vector({DIMENSION}) NOT NULL,
    PRIMARY KEY (source, position)
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""


def connecter(dsn: str | None = None) -> Connexion:
    """Ouvre une connexion, active pgvector et crée les tables si besoin."""
    conn = psycopg.connect(dsn or os.environ.get("ASSISTANT_DSN", DSN_PAR_DEFAUT), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute(SCHEMA)
    return conn


def version_en_base(conn: Connexion, source: str) -> str | None:
    """La version enregistrée pour ce document, ou None s'il n'est pas en base."""
    ligne = conn.execute("SELECT version FROM documents WHERE source = %s", (source,)).fetchone()
    return None if ligne is None else str(ligne[0])


def enregistrer(
    conn: Connexion, doc: Document, chunks: Sequence[Chunk], vecteurs: Vecteurs, version: str
) -> None:
    """Remplace le document, ses chunks et leurs vecteurs, dans une seule transaction."""
    if len(chunks) != len(vecteurs):
        raise ValueError("Il faut exactement un vecteur par chunk.")
    with conn.transaction():
        conn.execute("DELETE FROM documents WHERE source = %s", (doc.source,))
        conn.execute(
            "INSERT INTO documents (source, version) VALUES (%s, %s)", (doc.source, version)
        )
        with conn.cursor() as curseur:
            curseur.executemany(
                "INSERT INTO chunks (source, position, doc_empreinte, texte, debut, fin, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (c.source, c.position, c.doc_empreinte, c.texte, c.debut, c.fin, v)
                    for c, v in zip(chunks, vecteurs, strict=True)
                ],
            )


def supprimer_absents(conn: Connexion, sources_presentes: set[str]) -> int:
    """Supprime les documents qui ne sont plus dans le corpus. Renvoie leur nombre."""
    with conn.transaction():
        curseur = conn.execute(
            "DELETE FROM documents WHERE NOT (source = ANY(%s))", (list(sources_presentes),)
        )
    return curseur.rowcount


def charger_chunks(conn: Connexion) -> list[Chunk]:
    """Tous les chunks de la base, dans un ordre stable."""
    lignes = conn.execute(
        "SELECT source, doc_empreinte, position, texte, debut, fin FROM chunks "
        "ORDER BY source, position"
    ).fetchall()
    return [
        Chunk(source=s, doc_empreinte=e, position=p, texte=t, debut=d, fin=f)
        for s, e, p, t, d, f in lignes
    ]


def recherche_dense(conn: Connexion, vecteur: Vecteurs, k: int) -> list[tuple[Chunk, float]]:
    """Les k chunks les plus proches du vecteur, avec leur similarité cosinus."""
    lignes = conn.execute(
        """
        SELECT source, doc_empreinte, position, texte, debut, fin,
               1 - (embedding <=> %s) AS similarite
        FROM chunks
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        (vecteur, vecteur, k),
    ).fetchall()
    return [
        (Chunk(source=s, doc_empreinte=e, position=p, texte=t, debut=d, fin=f), float(sim))
        for s, e, p, t, d, f, sim in lignes
    ]


def compter(conn: Connexion) -> tuple[int, int]:
    """Nombre de documents et de chunks en base."""
    ligne = conn.execute(
        "SELECT (SELECT COUNT(*) FROM documents), (SELECT COUNT(*) FROM chunks)"
    ).fetchone()
    if ligne is None:
        return 0, 0
    return int(ligne[0]), int(ligne[1])
