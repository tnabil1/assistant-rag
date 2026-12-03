"""Interface en ligne de commande de l'assistant."""

from importlib import metadata
from pathlib import Path
from typing import Annotated

import typer

from assistant_rag.index import IndexMemoire

app = typer.Typer(
    help="Assistant RAG multilingue pour la boutique Biolia.",
    no_args_is_help=True,
)


@app.command()
def chercher(
    question: Annotated[str, typer.Argument(help="La question, en français, arabe ou anglais.")],
    corpus: Annotated[
        Path, typer.Option(help="Dossier des documents.", exists=True, file_okay=False)
    ] = Path("corpus"),
    k: Annotated[int, typer.Option("-k", help="Nombre de passages renvoyés.", min=1)] = 3,
) -> None:
    """Renvoie les passages les plus proches de la question, par le sens."""
    index = IndexMemoire.depuis_dossier(corpus)
    for rang, resultat in enumerate(index.rechercher(question, k=k), start=1):
        c = resultat.chunk
        apercu = c.texte[:120].replace("\n", " ")
        typer.echo(f"{rang}. [{resultat.score:.3f}] {c.source}\n   {apercu}...\n")


@app.command()
def version() -> None:
    """Affiche la version de l'assistant."""
    typer.echo(f"assistant-rag {metadata.version('assistant-rag')}")
