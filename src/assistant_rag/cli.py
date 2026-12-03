"""Interface en ligne de commande de l'assistant."""

import time
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from typing import Annotated

import httpx
import psycopg
import typer

from assistant_rag import eval_generation, evaluation
from assistant_rag.generation import PROMPTS, VERSION_PAR_DEFAUT, GenerateurOllama, repondre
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
OptionModele = Annotated[str | None, typer.Option(help="Modèle Ollama à utiliser.")]
OptionPrompt = Annotated[str, typer.Option(help=f"Version du prompt ({', '.join(PROMPTS)}).")]
MESSAGE_LLM_INJOIGNABLE = (
    "Erreur : le LLM est injoignable ou le modèle est absent. "
    "Lancez « docker compose up -d » et téléchargez le modèle."
)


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


def verifier_prompt(version: str) -> None:
    """Refuse une version de prompt inconnue avant de lancer le moindre calcul."""
    if version not in PROMPTS:
        raise typer.BadParameter(
            f"version inconnue (connues : {', '.join(PROMPTS)}).", param_hint="--prompt"
        )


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
    modele: OptionModele = None,
    prompt: OptionPrompt = VERSION_PAR_DEFAUT,
) -> None:
    """Répond à la question d'un client à partir des documents, en citant les sources."""
    verifier_prompt(prompt)
    debut = time.perf_counter()
    with ouvrir_connexion() as conn:
        index = ouvrir_index(conn)
        try:
            reponse = repondre(
                index,
                question,
                GenerateurOllama(modele=modele),
                k=k,
                mode=mode,
                reranker=reranker,
                version_prompt=prompt,
            )
        except httpx.HTTPError as erreur:
            typer.echo(MESSAGE_LLM_INJOIGNABLE, err=True)
            raise typer.Exit(1) from erreur
    duree = time.perf_counter() - debut

    typer.echo(f"\n{reponse.texte}\n")
    typer.echo("Sources :")
    for numero, passage in enumerate(reponse.passages, start=1):
        marque = "*" if numero in reponse.citations else " "
        c = passage.chunk
        typer.echo(f" {marque} [{numero}] {c.source} (caractères {c.debut} à {c.fin})")
    if reponse.citations_invalides:
        typer.echo(f"\nAttention : citations inexistantes : {reponse.citations_invalides}")
    if not reponse.citations:
        typer.echo("\nAttention : la réponse ne cite aucune source.")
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
def evaluer_reponses(
    fichier: Annotated[
        Path, typer.Option(help="Fichier JSONL des cas.", exists=True, dir_okay=False)
    ] = Path("eval/generation.jsonl"),
    modele: OptionModele = None,
    prompt: OptionPrompt = VERSION_PAR_DEFAUT,
    k: Annotated[int, typer.Option("-k", help="Nombre de passages fournis au LLM.", min=1)] = 3,
    mode: OptionMode = Mode.HYBRIDE,
    reranker: OptionReranker = True,
) -> None:
    """Mesure la qualité des réponses générées : faits, citations, langue et refus."""
    verifier_prompt(prompt)
    tous_les_cas = eval_generation.charger_cas(fichier)
    generateur = GenerateurOllama(modele=modele)
    typer.echo(f"Modèle : {generateur.modele}, prompt : {prompt}\n")

    resultats: list[eval_generation.ResultatGeneration] = []
    with ouvrir_connexion() as conn:
        index = ouvrir_index(conn)
        for cas in tous_les_cas:
            try:
                r = eval_generation.evaluer_cas(
                    index,
                    cas,
                    generateur,
                    k=k,
                    mode=mode,
                    reranker=reranker,
                    version_prompt=prompt,
                )
            except httpx.HTTPError as erreur:
                typer.echo(MESSAGE_LLM_INJOIGNABLE, err=True)
                raise typer.Exit(1) from erreur
            resultats.append(r)

            marque = "OK   " if r.correcte else "RATÉ "
            if cas.refus:
                detail = "refus détecté" if r.refus_detecte else "refus manquant"
            else:
                detail = f"faits {r.faits_trouves}/{len(cas.faits)}"
            citation = "cité" if r.cite else "non cité"
            typer.echo(
                f"{marque} {cas.identifiant} [{cas.langue}->{r.langue}] {detail:<15} "
                f"{citation:<9} {r.duree:5.1f} s  {cas.question}"
            )
            if not r.correcte or not r.langue_ok:
                typer.echo(f"        réponse : {r.reponse[:200]!r}")

    par_langue: defaultdict[str, list[eval_generation.ResultatGeneration]] = defaultdict(list)
    for r in resultats:
        par_langue[r.cas.langue].append(r)

    typer.echo(f"\n{'':8} {'n':>3} {'exactes':>8} {'citées':>7} {'langue':>7} {'durée':>7}")
    for nom, groupe in [("global", resultats), *sorted(par_langue.items())]:
        s = eval_generation.synthetiser(groupe)
        typer.echo(
            f"{nom:<8} {s.n:>3} {s.exactitude:>8.2f} {s.citations:>7.2f} "
            f"{s.langue:>7.2f} {s.duree_moyenne:>6.1f}s"
        )


@app.command()
def version() -> None:
    """Affiche la version de l'assistant."""
    typer.echo(f"assistant-rag {metadata.version('assistant-rag')}")
