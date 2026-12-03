"""Interface en ligne de commande de l'assistant."""

import time
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from typing import Annotated

import httpx
import psycopg
import typer

from assistant_rag import evaluation
from assistant_rag.generation import GenerateurOllama, repondre
from assistant_rag.index import Mode
from assistant_rag.indexation import indexer_dossier
from assistant_rag.recherche import IndexPostgres
from assistant_rag.reranking import rechercher_et_reordonner
from assistant_rag.stockage import Connexion, compter, connecter

app = typer.Typer(
    help="Assistant RAG multilingue pour la boutique Biolia.",
    no_args_is_help=True,
)

OptionMode = Annotated[Mode, typer.Option(help="Mode de recherche.")]
OptionReranker = Annotated[
    bool,
    typer.Option(
        "--reranker/--sans-reranker", help="Réordonne les candidats avec le cross-encodeur."
    ),
]


def ouvrir_connexion() -> Connexion:
    """Connexion à PostgreSQL, avec un message clair si la base est injoignable."""
    try:
        return connecter()
    except psycopg.OperationalError as erreur:
        typer.echo(
            "Erreur : PostgreSQL est injoignable. Lancez « docker compose up -d ».", err=True
        )
        raise typer.Exit(1) from erreur


def ouvrir_index(conn: Connexion) -> IndexPostgres:
    """Index de recherche, avec un message clair si la base est vide."""
    try:
        return IndexPostgres(conn)
    except ValueError as erreur:
        typer.echo(f"Erreur : {erreur}", err=True)
        raise typer.Exit(1) from erreur


@app.command()
def indexer(
    corpus: Annotated[
        Path, typer.Option(help="Dossier des documents.", exists=True, file_okay=False)
    ] = Path("corpus"),
    taille: Annotated[int, typer.Option(help="Taille d'un chunk, en mots.", min=1)] = 120,
    chevauchement: Annotated[
        int, typer.Option(help="Mots communs entre deux chunks consécutifs.", min=0)
    ] = 20,
) -> None:
    """Indexe le dossier dans PostgreSQL : seuls les documents nouveaux ou modifiés sont recalculés."""
    if chevauchement >= taille:
        raise typer.BadParameter(
            "doit être strictement inférieur à --taille.", param_hint="--chevauchement"
        )
    debut = time.perf_counter()
    with ouvrir_connexion() as conn:
        statuts = indexer_dossier(conn, corpus, taille=taille, chevauchement=chevauchement)
        nb_documents, nb_chunks = compter(conn)
    duree = time.perf_counter() - debut

    typer.echo(", ".join(f"{nombre} {statut}" for statut, nombre in sorted(statuts.items())))
    typer.echo(f"Base : {nb_documents} document(s), {nb_chunks} chunk(s). Durée : {duree:.1f} s")


@app.command()
def chercher(
    question: Annotated[str, typer.Argument(help="La question, en français, arabe ou anglais.")],
    k: Annotated[int, typer.Option("-k", help="Nombre de passages renvoyés.", min=1)] = 3,
    mode: OptionMode = Mode.HYBRIDE,
    reranker: OptionReranker = True,
) -> None:
    """Renvoie les passages les plus pertinents pour la question."""
    with ouvrir_connexion() as conn:
        index = ouvrir_index(conn)
        if reranker:
            resultats = rechercher_et_reordonner(index, question, k=k, mode=mode)
        else:
            resultats = index.rechercher(question, k=k, mode=mode)

    for rang, resultat in enumerate(resultats, start=1):
        c = resultat.chunk
        apercu = c.texte[:120].replace("\n", " ")
        typer.echo(f"{rang}. [{resultat.score:.3f}] {c.source}\n   {apercu}...\n")


@app.command()
def demander(
    question: Annotated[str, typer.Argument(help="La question du client.")],
    k: Annotated[int, typer.Option("-k", help="Nombre de passages fournis au LLM.", min=1)] = 3,
    mode: OptionMode = Mode.HYBRIDE,
    reranker: OptionReranker = True,
) -> None:
    """Répond à la question d'un client à partir des documents, en citant les sources."""
    debut = time.perf_counter()
    with ouvrir_connexion() as conn:
        index = ouvrir_index(conn)
        try:
            reponse = repondre(
                index, question, GenerateurOllama(), k=k, mode=mode, reranker=reranker
            )
        except httpx.HTTPError as erreur:
            typer.echo(
                "Erreur : le LLM est injoignable ou le modèle est absent. "
                "Lancez « docker compose up -d » et téléchargez le modèle.",
                err=True,
            )
            raise typer.Exit(1) from erreur
    duree = time.perf_counter() - debut

    typer.echo(f"\n{reponse.texte}\n")
    typer.echo("Sources :")
    for numero, passage in enumerate(reponse.passages, start=1):
        marque = "*" if numero in reponse.citations else " "
        c = passage.chunk
        typer.echo(f" {marque} [{numero}] {c.source} (caractères {c.debut} à {c.fin})")
    if reponse.citations_invalides:
        typer.echo(
            f"\nAttention : citations inexistantes : {reponse.citations_invalides}", err=True
        )
    if not reponse.citations:
        typer.echo("\nAttention : la réponse ne cite aucune source.", err=True)
    typer.echo(f"\nDurée : {duree:.1f} s")


@app.command()
def evaluer(
    questions: Annotated[
        Path, typer.Option(help="Fichier JSONL des questions.", exists=True, dir_okay=False)
    ] = Path("eval/questions.jsonl"),
    k: Annotated[int, typer.Option("-k", help="Nombre de documents pris en compte.", min=1)] = 3,
    mode: OptionMode = Mode.HYBRIDE,
    reranker: OptionReranker = True,
) -> None:
    """Mesure la qualité de la recherche sur le jeu de questions de référence."""
    jeu = evaluation.charger_questions(questions)
    with ouvrir_connexion() as conn:
        index = ouvrir_index(conn)
        debut = time.perf_counter()
        resultats = evaluation.evaluer(index, jeu, k=k, mode=mode, reranker=reranker)
        duree = time.perf_counter() - debut

    typer.echo(f"Mode : {mode}{' + reranker' if reranker else ''}\n")

    for r in resultats:
        marque = "OK   " if r.hit else "RATÉ "
        rang = f"rang {round(1 / r.rr)}" if r.rr else "absent"
        typer.echo(
            f"{marque} {r.question.identifiant} [{r.question.langue}] {rang:<8} {r.question.texte}"
        )
        if not r.hit:
            typer.echo(f"        attendu : {', '.join(sorted(r.question.pertinents))}")
            typer.echo(f"        obtenu  : {', '.join(r.classement[:k])}")

    par_langue: defaultdict[str, list[evaluation.ResultatQuestion]] = defaultdict(list)
    for r in resultats:
        par_langue[r.question.langue].append(r)

    typer.echo(f"\n{'':8} {'n':>3} {f'hit@{k}':>7} {f'recall@{k}':>9} {'MRR':>6}")
    for nom, groupe in [("global", resultats), *sorted(par_langue.items())]:
        hit, recall, mrr = evaluation.moyennes(groupe)
        typer.echo(f"{nom:<8} {len(groupe):>3} {hit:>7.2f} {recall:>9.2f} {mrr:>6.2f}")

    typer.echo(
        f"\nDurée : {duree:.1f} s pour {len(jeu)} questions ({duree / len(jeu):.2f} s par question)"
    )


@app.command()
def version() -> None:
    """Affiche la version de l'assistant."""
    typer.echo(f"assistant-rag {metadata.version('assistant-rag')}")
