# Journal des expériences

Corpus : 19 documents (français, arabe, anglais). Jeu de recherche : 28 questions. Jeu de génération : 19 cas.

## Recherche (k = 1)

| Configuration | hit@1 | MRR | Temps / question |
|---|---|---|---|
| Dense (multilingual-e5-small) | 0,82 | 0,89 | < 0,1 s |
| Lexicale (BM25) | 0,75 | 0,81 | < 0,1 s |
| Hybride (RRF) | 0,82 | 0,87 | < 0,1 s |
| Hybride + reranker (bge-reranker-v2-m3) | **0,96** | **0,98** | 2,0 s |

- L'hybride améliore le français (hit@1 0,83 à 0,94) mais dégrade les questions entre langues : BM25 n'a aucun mot commun à exploiter.
- Le reranker corrige les distracteurs et les questions entre langues. Configuration retenue : hybride + reranker.

## Génération (qwen2.5:3b, 3 passages)

| Prompt | Exactitude | Citations | Langue |
|---|---|---|---|
| **v1** | **0,89** | 0,81 | **1,00** |
| v2 : exemple dans le prompt | 0,74 | 0,94 | 0,74 |
| v3 : citations obligatoires, langue par requête | 0,63 | 1,00 | 0,89 |

- v2 : le modèle recopie l'exemple mot pour mot sur des questions sans rapport, et répond en français aux questions anglaises.
- v3 : 100 % de citations, mais des réponses réduites à « [1] » ou hors sujet. La métrique de citation mesure la présence d'un numéro, pas sa justesse.
- Décision : v1. Erreur persistante sur les trois prompts : g11 (« oui » au lieu de « non » pour un produit ouvert), à tester avec un modèle plus grand.
- Évaluateur corrigé en cours de route : la conjonction arabe « و » collée aux mots créait de faux échecs.
