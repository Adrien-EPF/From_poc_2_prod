# From POC to Prod

Travaux pratiques du cours *From POC to Prod* (5A).

## Lab 1 : suggestion de tags Stack Overflow (POC)

**Objectif** : à partir du titre d'une question Stack Overflow, proposer ses tags. C'est une classification **multi-label** sur les 50 tags les plus fréquents.

Consigne du TP : livrer au moins un modèle de machine learning et un modèle de deep learning (par exemple BERT fine-tuné).

### Contenu

| Fichier | Description |
|---|---|
| [`Lab1/POC.ipynb`](Lab1/POC.ipynb) | Notebook du POC : exploration, préparation, baseline, modèles ML et DL, comparaison |
| [`Lab1/stackoverflow_posts.csv`](Lab1/stackoverflow_posts.csv) | Jeu de données (9 999 lignes post/tag, 4 609 posts, 681 tags) |
| [`Lab1/CONTEXT.md`](Lab1/CONTEXT.md) | Glossaire du domaine (post, tag, tags retenus, baseline…) |
| `Lab1/Cours_Instructions/` | Support de cours et consignes du TP |

### Démarche

1. **Exploration** : 1 à 5 tags par post ; les 50 tags les plus fréquents couvrent 55,8 % des occurrences.
2. **Préparation** : une ligne par post et une matrice de labels sur le top 50. Les posts sans aucun tag du top 50 sont écartés (762). Découpage 70/15/15 (train/val/test), graine 42.
3. **Baseline** : elle prédit toujours les tags les plus fréquents du train.
4. **Modèles ML** : TF-IDF (unigrammes et bigrammes) avec une régression logistique ou un LinearSVC en One-vs-Rest.
5. **Modèle DL** : DistilBERT (`distilbert-base-uncased`) fine-tuné avec une tête linéaire et une perte BCE, sur 6 époques.
6. **Seuil de décision** : il est choisi sur la validation, jamais sur le test.

### Résultats (jeu de test)

| Modèle | F1 micro | F1 macro | Precision@3 | Recall@3 |
|---|---|---|---|---|
| Baseline fréquence | 0.158 | 0.013 | 0.118 | 0.272 |
| TF-IDF + LogReg | 0.546 | 0.503 | 0.304 | 0.663 |
| TF-IDF + LinearSVC | 0.532 | 0.486 | 0.303 | 0.663 |
| **DistilBERT fine-tuné** | **0.572** | **0.503** | **0.337** | **0.726** |

Les deux familles de modèles battent nettement la baseline. DistilBERT obtient les meilleurs scores, mais son avance sur la régression logistique reste faible, alors que celle-ci est bien plus légère.

### Limites

- Seul le titre est utilisé, pas le corps de la question.
- Le jeu de données est petit (environ 4 600 posts) et limité à 50 tags.
- Les labels sont bruités et certains tags sont fortement corrélés (`c#`, `.net`, `asp.net`).

### Lancer le notebook

Le notebook tourne sur Google Colab (avec un GPU recommandé pour DistilBERT) ou en local, avec `stackoverflow_posts.csv` dans le dossier courant.

```bash
pip install numpy pandas matplotlib scikit-learn torch transformers
jupyter notebook Lab1/POC.ipynb
```

### Pistes pour la mise en production

- Sortir le code du notebook en modules : prétraitement, entraînement, évaluation.
- Versionner le code et les données, et ajouter des tests unitaires.
- Exposer le modèle dans un micro-service (`POST /suggest-tags`).
- Suivre les métriques et ré-entraîner le modèle périodiquement.
