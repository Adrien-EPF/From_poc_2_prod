# From POC to Prod

Travaux pratiques du cours *From POC to Prod* (5A).

Le projet propose les tags d'une question Stack Overflow. Il va du notebook au service en ligne : POC (Lab 1), checkpoints et API (TP2), interface, déploiement, puis un **modèle v2** entraîné sur 200 000 questions, décrit juste après le Lab 1.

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
| TF-IDF + LogReg | 0.546 | **0.503** | 0.304 | 0.663 |
| TF-IDF + LinearSVC | 0.532 | 0.486 | 0.303 | 0.663 |
| **DistilBERT fine-tuné** | **0.572** | 0.491 | **0.329** | **0.711** |

Les deux familles de modèles battent nettement la baseline. DistilBERT obtient les meilleurs scores en F1 micro et en top 3, mais son avance sur la régression logistique reste faible, alors que celle-ci est bien plus légère. La régression logistique reste devant en F1 macro.

Ces scores viennent de la dernière exécution du notebook, faite sur CPU pendant le TP2. La première exécution, sur GPU, donnait le même F1 micro pour DistilBERT et un F1 macro de 0.503.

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

## Modèle v2 : plus de données, 200 tags, corps de la question

Le modèle du POC (v1) avait trois limites : peu de données (environ 2 700 titres d'entraînement, tous de début 2010), 50 tags, et le titre comme seule entrée. Le modèle v2 garde DistilBERT, pour tenir dans la même instance gratuite, et change les données.

| | v1 | v2 |
|---|---|---|
| Questions d'entraînement | environ 2 700, début 2010 | 200 000, de 2008 à 2022 |
| Tags retenus | 50 | 200 |
| Entrée | titre | titre, et corps facultatif |
| Longueur lue | 32 tokens | 128 tokens |

### v1 contre v2

La comparaison porte sur les 42 tags que les deux modèles connaissent. Aucun des deux jeux de test n'a servi à entraîner le modèle v2 : les posts du jeu de données v1 ont été retirés de ses données.

| Jeu de test | Modèle | F1 micro | F1 macro | Precision@3 | Recall@3 |
|---|---|---|---|---|---|
| Test 2010 (563 posts) | v1 | 0.574 | 0.491 | 0.324 | 0.716 |
| | **v2, titre seul** | **0.648** | **0.573** | **0.381** | **0.835** |
| Test toutes années (7 425 posts) | v1 | 0.482 | 0.445 | 0.278 | 0.600 |
| | v2, titre seul | 0.667 | 0.568 | 0.379 | 0.833 |
| | **v2, titre et corps** | **0.766** | **0.654** | **0.424** | **0.929** |

Le modèle v2 gagne même sur les questions de 2010, le terrain du modèle v1. Celui-ci perd 9 points de F1 micro sur les questions de toutes les années.

### Modèle ML contre modèle DL, sur les 200 tags

Les deux modèles sont entraînés sur les mêmes questions et évalués sur les 10 000 posts du test toutes années.

| Modèle | Entrée | F1 micro | F1 macro | Precision@3 | Recall@3 |
|---|---|---|---|---|---|
| TF-IDF + régression logistique | titre | 0.581 | 0.506 | 0.399 | 0.676 |
| | titre et corps | 0.663 | 0.526 | 0.473 | 0.806 |
| **DistilBERT v2** | titre | 0.627 | 0.548 | 0.432 | 0.733 |
| | **titre et corps** | **0.715** | **0.613** | **0.499** | **0.849** |

Ces scores ne se comparent pas à ceux du Lab 1 : les questions et le nombre de tags sont différents.

### Choix

- **Données** : [`mikex86/stackoverflow-posts`](https://huggingface.co/datasets/mikex86/stackoverflow-posts) (CC BY-SA), figé à une révision. Le script lit un bloc dans un fichier sur trois, donc toutes les années, sans télécharger les 34 Go. Les années récentes pèsent jusqu'à 3 fois plus.
- **Corps facultatif** : à chaque époque, chaque question est lue avec ou sans son corps, au hasard. Un seul modèle sait donc répondre dans les deux cas.
- **Seuil de décision** : 0,35, choisi sur la validation.
- **Régression logistique** : ajustée par descente de gradient stochastique, car `liblinear`, utilisé dans le POC, prend plusieurs minutes par tag à cette échelle.

Limites : les 200 tags couvrent 54 % des usages de tags de l'échantillon, et les données s'arrêtent fin 2022.

### Reproduire

| Fichier | Rôle |
|---|---|
| [`Lab1/TRAIN_V2.ipynb`](Lab1/TRAIN_V2.ipynb) | Entraînement de DistilBERT, évaluation et publication, sur Google Colab avec un GPU T4 |
| [`Lab1/build_dataset.py`](Lab1/build_dataset.py) | Construit `Lab1/data/` (non versionné), toujours avec les mêmes découpages |
| [`Lab1/train_tfidf.py`](Lab1/train_tfidf.py) | Modèle ML, sur CPU ; scores dans `tfidf_v2_results.json` |
| [`Lab1/evaluation.py`](Lab1/evaluation.py) | Métriques et comparaison sur les tags communs |

Les scores de DistilBERT sont publiés avec le modèle, dans [`results.json`](https://huggingface.co/AdrienZbra/so-tags-distilbert-v2/blob/main/results.json).

## TP2 : checkpoints du modèle DL et API de prédiction

Le TP2 part du POC du Lab 1. Il ajoute des checkpoints à l'entraînement de DistilBERT et une API qui sert le modèle, avec un endpoint pour une question et un endpoint pour un lot.

Avant ce TP, nous avons installé et lancé le dépôt d'un autre étudiant pour mesurer l'effort nécessaire à faire tourner le code de quelqu'un d'autre. Ce clone (`Test_intsallation/`) n'est pas versionné.

### Fichiers ajoutés

| Fichier | Rôle |
|---|---|
| [`Lab1/tag_model.py`](Lab1/tag_model.py) | Modèle DistilBERT, entraînement avec checkpoints, export et chargement pour l'inférence. Il est partagé par le notebook et l'API. |
| [`Lab1/api.py`](Lab1/api.py) | API FastAPI : `GET /health`, `GET /info`, `POST /predict`, `POST /predict/batch`, `POST /explain` |
| [`Lab1/test_api.py`](Lab1/test_api.py) | Tests de l'API avec un faux modèle, qui tournent sans GPU ni poids |
| [`Lab1/requirements.txt`](Lab1/requirements.txt) | Dépendances |

### Checkpoints

La cellule DistilBERT du notebook appelle `tag_model.train`, qui écrit dans `Lab1/checkpoints/distilbert/` après chaque époque :

- **`last.pt`** : poids, état de l'optimiseur et du scheduler, état du générateur aléatoire, numéro d'époque et historique des scores.
- **`best.pt`** : poids de l'époque qui a le meilleur F1 micro en validation. Il n'est réécrit que si ce score progresse.

Si l'entraînement s'arrête (déconnexion Colab, machine coupée), relancer la cellule reprend à l'époque suivante au lieu de tout recommencer. Le notebook affiche alors `reprise depuis ... : époque N/6`. Pour repartir de zéro, il faut supprimer le dossier ou passer `resume=False`. Chaque fichier est écrit sous un nom temporaire puis renommé : une coupure pendant l'écriture n'abîme donc pas le checkpoint précédent.

À la fin de l'entraînement, le modèle recharge `best.pt`. La cellule suivante exporte ensuite `Lab1/models/distilbert_tags/`, un dossier autonome qui contient les poids, la config, le tokenizer, la liste des 50 tags et le seuil de décision. C'est ce dossier que l'API charge.

Les dossiers `checkpoints/` et `models/` pèsent plusieurs centaines de Mo et ne sont pas versionnés.

### API

```bash
cd Lab1
pip install -r requirements.txt
hf download AdrienZbra/so-tags-distilbert-v2 --local-dir models/so_tags_v2
MODEL_DIR=models/so_tags_v2 uvicorn api:app --port 8000
```

La documentation interactive est sur http://localhost:8000/docs. Sans la variable d'environnement `MODEL_DIR`, l'API charge `models/distilbert_tags/`, le modèle v1 exporté par `POC.ipynb`. Sous PowerShell, la définir avant, avec `$env:MODEL_DIR = 'models/so_tags_v2'`.

**Une question** : `POST /predict`. Le champ `body` est facultatif.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "How to parse JSON in Python?", "body": ""}'
```

```json
{"title": "How to parse JSON in Python?",
 "tags": ["json", "python", "parsing"],
 "top": [{"tag": "json", "score": 0.977},
         {"tag": "python", "score": 0.9208},
         {"tag": "parsing", "score": 0.3585}, ...]}
```

**Un lot** : `POST /predict/batch`, de 1 à 256 titres, sans corps. Les prédictions sont renvoyées dans l'ordre des titres, sous la clé `predictions`.

```bash
curl -X POST localhost:8000/predict/batch -H "Content-Type: application/json" \
     -d '{"titles": ["LINQ group by in C#", "How to center a div with CSS?"]}'
```

**Une explication** : `POST /explain`, pour 1 à 10 tags et un titre de 40 mots au plus. Chaque mot du titre est retiré à tour de rôle : `weights` donne la baisse du score du tag, mot par mot.

```bash
curl -X POST localhost:8000/explain -H "Content-Type: application/json" \
     -d '{"title": "LINQ group by in C#", "tags": ["linq"]}'
```

```json
{"words": ["LINQ", "group", "by", "in", "C#"],
 "tags": [{"tag": "linq", "score": 0.9546, "weights": [0.711, 0.0252, 0.0156, -0.0033, -0.0147]}]}
```

**Le modèle chargé** : `GET /info` renvoie son seuil de décision, ses tags, et s'il lit le corps.

- `tags` contient les tags dont le score dépasse le seuil choisi en validation. La liste peut être vide.
- `top` contient les 10 tags les plus probables avec leur score.
- Un titre vide ou un lot vide, ou de plus de 256 titres, renvoie une erreur `422`.

### Tests

```bash
cd Lab1
pytest test_api.py
```

## Interface Streamlit

[`Lab1/streamlit_app.py`](Lab1/streamlit_app.py) est une page web pour utiliser le modèle sans passer par `curl`. Elle ne charge pas le modèle : elle appelle l'API en HTTP, ce qui garde l'interface séparée du service de prédiction.

```bash
cd Lab1
uvicorn api:app --port 8000          # terminal 1 : l'API
streamlit run streamlit_app.py       # terminal 2 : la page, sur http://localhost:8501
```

- **Seuil d'affichage** : les tags dont le score est inférieur sont masqués. Il vaut au départ le seuil du modèle, et le déplacer ne rappelle pas l'API.
- **Une question** : un titre, et un corps si le modèle le lit, donnent les tags suggérés et leurs scores.
- **Question au hasard** : tirée de 500 posts du jeu de test v2 (`question_library.json`, produit par `build_library.py`). Après la prédiction, la page affiche les vrais tags et la part trouvée par le modèle.
- **Expliquer ces tags** : les mots du titre sont surlignés selon leur influence sur chaque tag.
- **Lot de titres** : un titre par ligne, ou un fichier CSV avec une colonne `title` (sinon la première colonne est utilisée). Les titres sont envoyés à l'API par paquets de 32, avec une barre de progression. La page affiche les tags les plus fréquents et un tableau qu'on peut télécharger en CSV.
- **Historique** : les 15 dernières questions de la session, à rouvrir d'un clic.
- **Barre latérale** : l'état de l'API, vérifié avec `GET /info`, et l'historique.

Le thème ([`Lab1/ink.py`](Lab1/ink.py)) s'inspire du jeu Splatoon : deux encres tirées au hasard à chaque session, parmi quatre duos. Tout est dessiné en CSS et en SVG, sans logo, personnage ni police du jeu.

Par défaut, la page appelle `http://127.0.0.1:8000`. Pour une autre adresse, définir la variable d'environnement `API_URL`. On évite `localhost` : sous Windows, ce nom est d'abord résolu en IPv6 alors qu'uvicorn n'écoute qu'en IPv4, et chaque appel prend alors 2 secondes de plus.

Les tests de la page ([`Lab1/test_streamlit_app.py`](Lab1/test_streamlit_app.py)) utilisent `streamlit.testing.AppTest` avec une fausse API. Ils tournent sans serveur et sans modèle :

```bash
cd Lab1
pytest test_streamlit_app.py
```

## Docker et déploiement sur Render

L'API et la page Streamlit sont livrées dans deux images Docker et déployées comme deux services web sur le plan gratuit de Render.

| Fichier | Rôle |
|---|---|
| [`Lab1/Dockerfile.api`](Lab1/Dockerfile.api) | Image de l'API : torch en version CPU, transformers et FastAPI. Le modèle est téléchargé depuis Hugging Face pendant le build. |
| [`Lab1/Dockerfile.app`](Lab1/Dockerfile.app) | Image de la page Streamlit, sans torch |
| `Lab1/requirements-api.txt`, `Lab1/requirements-app.txt` | Dépendances de chaque image, avec les versions figées |
| [`render.yaml`](render.yaml) | Blueprint Render qui décrit les deux services |

### Le modèle sur Hugging Face

Le modèle n'est pas dans Git (voir plus haut). Le dossier exporté est publié sur le dépôt public [`AdrienZbra/so-tags-distilbert-v2`](https://huggingface.co/AdrienZbra/so-tags-distilbert-v2), et l'image de l'API le télécharge pendant le build (argument `HF_REPO`). Pour revenir au modèle v1, donner `Adezbraaaa/so-tags-distilbert` : l'API et la page acceptent les deux.

### Tenir dans 512 Mo de RAM

Les mesures de cette partie ont été faites avec le modèle v1. Une instance gratuite de Render a 512 Mo de mémoire. En float32, l'API en consommait environ 760.

| Variante | F1 micro | F1 macro | Precision@3 | Taille | Verdict |
|---|---|---|---|---|---|
| float32 (export du notebook) | 0.572 | 0.491 | 0.329 | 255 Mo | Trop gourmande |
| int8 (quantification dynamique) | 0.540 | 0.399 | 0.324 | 138 Mo | Perte de score trop forte |
| **bfloat16** | **0.574** | **0.495** | **0.329** | **128 Mo** | **Retenue** |

`tag_model.export` écrit donc les poids en bfloat16. `TagPredictor` les charge tels quels, sans passer par une copie en float32 : le modèle est d'abord construit sur le device `meta`, qui n'alloue pas de mémoire. Dans un conteneur limité à 512 Mo, l'API occupe 416 Mo au repos et 423 Mo après un lot de 256 titres.

En contrepartie, le calcul en bfloat16 est environ 4 fois plus lent que le float32 sur un CPU qui ne le gère pas nativement. Un titre seul reste rapide, mais un lot de 32 titres prend quelques secondes en local et environ 30 secondes sur une instance gratuite. C'est pour cela que la page envoie les lots par paquets de 32.

Le notebook exporte désormais en bfloat16. Pour convertir un ancien export en float32 :

```python
import tag_model as tm
p = tm.TagPredictor('models/distilbert_tags')
tm.export(p.model, p.tok, p.tags, p.threshold, 'models/distilbert_tags_bf16')
```

### Lancer les images en local

```bash
cd Lab1
docker build -f Dockerfile.api --build-arg HF_REPO=AdrienZbra/so-tags-distilbert-v2 -t so-tags-api .
docker build -f Dockerfile.app -t so-tags-app .
docker run -d -p 8000:8000 --memory=512m so-tags-api
docker run -d -p 8501:8501 -e API_URL=http://host.docker.internal:8000 so-tags-app
```

### Déployer sur Render

1. Dans le tableau de bord Render : **New > Blueprint**, puis choisir ce dépôt GitHub. Render lit `render.yaml` et crée les services `so-tags-api` et `so-tags-app`.
2. Renseigner les deux variables demandées :
   - `HF_REPO` : `AdrienZbra/so-tags-distilbert-v2`
   - `API_URL` : l'URL publique de l'API, par exemple `https://so-tags-api.onrender.com`. Les instances gratuites n'ont pas accès au réseau privé de Render.
3. Chaque push sur `main` redéploie le service concerné. Le filtre `buildFilter` évite de reconstruire l'API quand seule la page change.

Sur le plan gratuit, un service s'endort après 15 minutes sans requête. Le premier appel suivant prend alors environ une minute.
