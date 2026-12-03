"""API web de l'assistant : recherche de passages et réponses avec citations."""

import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib import metadata

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from assistant_rag.embeddings import charger_modele
from assistant_rag.generation import Generateur, GenerateurOllama, repondre
from assistant_rag.index import Mode, Recherchable, ResultatRecherche
from assistant_rag.recherche import IndexPostgres
from assistant_rag.reranking import charger_reranker, rechercher_et_reordonner
from assistant_rag.stockage import connecter


@dataclass
class Services:
    """Les ressources partagées par toutes les requêtes, chargées une seule fois au démarrage."""

    index: Recherchable
    generateur: Generateur
    modele: str
    nb_chunks: int
    fermer: Callable[[], None]
    verrou: threading.Lock = field(default_factory=threading.Lock)


def services_par_defaut() -> Services:
    """Connexion à PostgreSQL, index, LLM, et préchargement des modèles."""
    conn = connecter()
    index = IndexPostgres(conn)
    charger_modele()
    charger_reranker()
    generateur = GenerateurOllama()
    return Services(
        index=index,
        generateur=generateur,
        modele=generateur.modele,
        nb_chunks=len(index.chunks),
        fermer=conn.close,
    )


class RequeteRecherche(BaseModel):
    """Le corps d'une requête : la question et les réglages de recherche."""

    question: str = Field(
        min_length=1,
        max_length=500,
        description="La question du client, en français, arabe ou anglais.",
    )
    k: int = Field(default=3, ge=1, le=10, description="Nombre de passages.")
    mode: Mode = Field(default=Mode.HYBRIDE, description="Mode de recherche.")
    reranker: bool = Field(
        default=True, description="Réordonner les candidats avec le cross-encodeur."
    )


class Passage(BaseModel):
    """Un passage retrouvé, avec sa position exacte dans le document."""

    numero: int
    source: str
    debut: int
    fin: int
    texte: str
    score: float


class Source(Passage):
    """Un passage fourni au LLM, et s'il l'a cité dans sa réponse."""

    cite: bool


class ReponseRecherche(BaseModel):
    passages: list[Passage]
    duree: float


class ReponseQuestion(BaseModel):
    reponse: str
    sources: list[Source]
    citations_invalides: list[int]
    duree: float


class EtatSante(BaseModel):
    statut: str
    version: str
    modele: str
    nb_chunks: int


def vers_passage(numero: int, resultat: ResultatRecherche) -> Passage:
    """Convertit un résultat interne en passage pour la réponse JSON."""
    c = resultat.chunk
    return Passage(
        numero=numero,
        source=c.source,
        debut=c.debut,
        fin=c.fin,
        texte=c.texte,
        score=resultat.score,
    )


def creer_app(fabrique: Callable[[], Services] = services_par_defaut) -> FastAPI:
    """Construit l'application. La fabrique de services peut être remplacée dans les tests."""

    @asynccontextmanager
    async def cycle_de_vie(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = fabrique()
        yield
        app.state.services.fermer()

    app = FastAPI(
        title="Assistant Biolia",
        description="Assistant RAG multilingue (français, arabe, anglais) pour le service client.",
        version=metadata.version("assistant-rag"),
        lifespan=cycle_de_vie,
    )

    def services(request: Request) -> Services:
        resultat: Services = request.app.state.services
        return resultat

    @app.get("/", include_in_schema=False)
    def accueil() -> RedirectResponse:
        """Redirige la racine vers la documentation interactive."""
        return RedirectResponse(url="/docs")

    @app.get("/sante")
    def sante(request: Request) -> EtatSante:
        """Indique que le service fonctionne, avec le modèle utilisé et la taille de l'index."""
        s = services(request)
        return EtatSante(statut="ok", version=app.version, modele=s.modele, nb_chunks=s.nb_chunks)

    @app.post("/chercher")
    def chercher(requete: RequeteRecherche, request: Request) -> ReponseRecherche:
        """Renvoie les passages les plus pertinents pour la question, sans générer de réponse."""
        s = services(request)
        debut = time.perf_counter()
        with s.verrou:
            if requete.reranker:
                resultats = rechercher_et_reordonner(
                    s.index, requete.question, k=requete.k, mode=requete.mode
                )
            else:
                resultats = s.index.rechercher(requete.question, k=requete.k, mode=requete.mode)
        return ReponseRecherche(
            passages=[vers_passage(n, r) for n, r in enumerate(resultats, start=1)],
            duree=time.perf_counter() - debut,
        )

    @app.post("/demander")
    def demander(requete: RequeteRecherche, request: Request) -> ReponseQuestion:
        """Répond à la question du client à partir des documents, en citant les sources."""
        s = services(request)
        debut = time.perf_counter()
        try:
            with s.verrou:
                reponse = repondre(
                    s.index,
                    requete.question,
                    s.generateur,
                    k=requete.k,
                    mode=requete.mode,
                    reranker=requete.reranker,
                )
        except httpx.HTTPError as erreur:
            raise HTTPException(
                status_code=503, detail="Le modèle de langage est indisponible."
            ) from erreur

        sources = [
            Source(**vers_passage(n, p).model_dump(), cite=n in reponse.citations)
            for n, p in enumerate(reponse.passages, start=1)
        ]
        return ReponseQuestion(
            reponse=reponse.texte,
            sources=sources,
            citations_invalides=reponse.citations_invalides,
            duree=time.perf_counter() - debut,
        )

    return app


app = creer_app()
