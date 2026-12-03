"""Indexation incrémentale d'un dossier dans PostgreSQL."""

from collections import Counter
from pathlib import Path

from docflow.modeles import Document
from docflow.pipeline import traiter_dossier

from assistant_rag.embeddings import MODELE, encoder_passages
from assistant_rag.stockage import Connexion, enregistrer, supprimer_absents, version_en_base


def calculer_version(doc: Document, taille: int, chevauchement: int) -> str:
    """Tout ce qui, s'il change, oblige à recalculer les chunks et leurs embeddings."""
    return f"{MODELE}|{taille}|{chevauchement}|{doc.empreinte}"


def indexer_dossier(
    conn: Connexion, dossier: Path, taille: int = 120, chevauchement: int = 20
) -> Counter[str]:
    """Indexe le dossier : ne recalcule que les documents nouveaux ou modifiés."""
    statuts: Counter[str] = Counter()
    sources_vues: set[str] = set()

    for resultat in traiter_dossier(dossier, taille=taille, chevauchement=chevauchement):
        doc = resultat.document
        if resultat.doublon:
            statuts["doublon"] += 1
            continue
        sources_vues.add(doc.source)

        version = calculer_version(doc, taille, chevauchement)
        ancienne = version_en_base(conn, doc.source)
        if ancienne == version:
            statuts["inchangé"] += 1
            continue

        vecteurs = encoder_passages([c.texte for c in resultat.chunks])
        enregistrer(conn, doc, resultat.chunks, vecteurs, version)
        statuts["nouveau" if ancienne is None else "mis à jour"] += 1

    statuts["supprimé"] = supprimer_absents(conn, sources_vues)
    return statuts
