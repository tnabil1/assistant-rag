"""Génération de réponses par un LLM, à partir des passages retrouvés."""

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from assistant_rag.index import Mode, Recherchable, ResultatRecherche
from assistant_rag.reranking import rechercher_et_reordonner

CITATION = re.compile(r"\[(\d+)\]")

INSTRUCTIONS = """Tu es l'assistant du service client de Biolia, une boutique en ligne marocaine de produits naturels.

Règles :
1. Réponds uniquement à partir des passages fournis. N'invente aucune information.
2. Après chaque information, cite le passage utilisé avec son numéro entre crochets, par exemple [1].
3. Si les passages ne contiennent pas la réponse, dis-le simplement et propose de contacter le service client.
4. Réponds dans la langue de la question : français, arabe ou anglais.
5. Sois bref : deux à quatre phrases."""

Message = dict[str, str]


@dataclass(frozen=True, slots=True)
class Reponse:
    """La réponse du LLM, les passages fournis, et les citations trouvées dans le texte."""

    texte: str
    passages: list[ResultatRecherche]
    citations: list[int]
    citations_invalides: list[int]


class Generateur(Protocol):
    """Tout objet capable de produire un texte à partir d'une liste de messages."""

    def generer(self, messages: Sequence[Message]) -> str: ...


class GenerateurOllama:
    """Appelle un modèle servi par Ollama."""

    def __init__(
        self, modele: str | None = None, url: str | None = None, timeout: float = 120.0
    ) -> None:
        self.modele = modele or os.environ.get("ASSISTANT_LLM", "qwen2.5:3b")
        adresse = url or os.environ.get("OLLAMA_URL", "http://localhost:11434")
        self._client = httpx.Client(base_url=adresse, timeout=timeout)

    def generer(self, messages: Sequence[Message]) -> str:
        reponse = self._client.post(
            "/api/chat",
            json={
                "model": self.modele,
                "messages": list(messages),
                "stream": False,
                "options": {"temperature": 0},
            },
        )
        reponse.raise_for_status()
        return str(reponse.json()["message"]["content"]).strip()


def construire_messages(question: str, passages: Sequence[ResultatRecherche]) -> list[Message]:
    """Le prompt : les consignes, puis les passages numérotés, puis la question."""
    contexte = "\n\n".join(
        f"[{numero}] (source : {p.chunk.source})\n{p.chunk.texte}"
        for numero, p in enumerate(passages, start=1)
    )
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": f"Passages :\n\n{contexte}\n\nQuestion : {question}"},
    ]


def extraire_citations(texte: str, nb_passages: int) -> tuple[list[int], list[int]]:
    """Les numéros cités dans la réponse, séparés en valides et en inexistants."""
    numeros = list(dict.fromkeys(int(n) for n in CITATION.findall(texte)))
    valides = [n for n in numeros if 1 <= n <= nb_passages]
    invalides = [n for n in numeros if not 1 <= n <= nb_passages]
    return valides, invalides


def repondre(
    index: Recherchable,
    question: str,
    generateur: Generateur,
    k: int = 3,
    mode: Mode = Mode.HYBRIDE,
    reranker: bool = True,
) -> Reponse:
    """La chaîne RAG complète : retrouver, construire le prompt, générer, vérifier les citations."""
    if reranker:
        passages = rechercher_et_reordonner(index, question, k=k, mode=mode)
    else:
        passages = index.rechercher(question, k=k, mode=mode)
    texte = generateur.generer(construire_messages(question, passages))
    valides, invalides = extraire_citations(texte, len(passages))
    return Reponse(texte=texte, passages=passages, citations=valides, citations_invalides=invalides)
