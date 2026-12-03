"""Tests de l'API, avec de faux services : ni base, ni modèle, ni LLM."""

from collections.abc import Iterator, Sequence

import httpx
import pytest
from docflow.modeles import Chunk
from fastapi.testclient import TestClient

from assistant_rag.api import Services, creer_app
from assistant_rag.generation import Message
from assistant_rag.index import Mode, ResultatRecherche


def resultat(source: str, texte: str) -> ResultatRecherche:
    chunk = Chunk(
        source=source, doc_empreinte="0" * 64, position=0, texte=texte, debut=0, fin=len(texte)
    )
    return ResultatRecherche(chunk=chunk, score=0.9)


class FauxIndex:
    def rechercher(
        self, question: str, k: int = 3, mode: Mode = Mode.DENSE
    ) -> list[ResultatRecherche]:
        return [
            resultat("fr/livraison.md", "Livraison en 48 h."),
            resultat("fr/retours.md", "14 jours."),
        ]


class FauxGenerateur:
    def generer(self, messages: Sequence[Message]) -> str:
        return "La livraison prend 48 heures [1]."


class GenerateurEnPanne:
    def generer(self, messages: Sequence[Message]) -> str:
        raise httpx.ConnectError("Ollama ne répond pas")


def faux_services() -> Services:
    return Services(
        index=FauxIndex(),
        generateur=FauxGenerateur(),
        modele="faux",
        nb_chunks=2,
        fermer=lambda: None,
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(creer_app(faux_services)) as c:
        yield c


def test_sante(client: TestClient) -> None:
    reponse = client.get("/sante")
    assert reponse.status_code == 200
    assert reponse.json()["statut"] == "ok"
    assert reponse.json()["nb_chunks"] == 2


def test_chercher(client: TestClient) -> None:
    reponse = client.post("/chercher", json={"question": "Délai ?", "reranker": False})
    assert reponse.status_code == 200
    passages = reponse.json()["passages"]
    assert [p["numero"] for p in passages] == [1, 2]
    assert passages[0]["source"] == "fr/livraison.md"


def test_demander_indique_les_sources_citees(client: TestClient) -> None:
    reponse = client.post("/demander", json={"question": "Délai ?", "reranker": False})
    assert reponse.status_code == 200
    donnees = reponse.json()
    assert donnees["reponse"] == "La livraison prend 48 heures [1]."
    assert [s["cite"] for s in donnees["sources"]] == [True, False]


@pytest.mark.parametrize(
    "corps",
    [
        {"question": ""},
        {"question": "Délai ?", "k": 50},
        {"question": "Délai ?", "mode": "magique"},
    ],
)
def test_requetes_invalides_refusees(client: TestClient, corps: dict[str, object]) -> None:
    assert client.post("/demander", json=corps).status_code == 422


def test_llm_en_panne_donne_une_erreur_503() -> None:
    def services_en_panne() -> Services:
        services = faux_services()
        services.generateur = GenerateurEnPanne()
        return services

    with TestClient(creer_app(services_en_panne)) as client:
        reponse = client.post("/demander", json={"question": "Délai ?", "reranker": False})
    assert reponse.status_code == 503


def test_la_racine_redirige_vers_la_documentation(client: TestClient) -> None:
    reponse = client.get("/", follow_redirects=False)
    assert reponse.status_code == 307
    assert reponse.headers["location"] == "/docs"
