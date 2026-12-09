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

## TP2 : checkpoints du modèle DL et API de prédiction

Le TP2 part du POC du Lab 1. Il ajoute des checkpoints à l'entraînement de DistilBERT et une API qui sert le modèle, avec un endpoint pour une question et un endpoint pour un lot.

Avant ce TP, nous avons installé et lancé le dépôt d'un autre étudiant pour mesurer l'effort nécessaire à faire tourner le code de quelqu'un d'autre. Ce clone (`Test_intsallation/`) n'est pas versionné.

### Fichiers ajoutés

| Fichier | Rôle |
|---|---|
| [`Lab1/tag_model.py`](Lab1/tag_model.py) | Modèle DistilBERT, entraînement avec checkpoints, export et chargement pour l'inférence. Il est partagé par le notebook et l'API. |
| [`Lab1/api.py`](Lab1/api.py) | API FastAPI : `GET /health`, `POST /predict`, `POST /predict/batch` |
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
# exécuter d'abord le notebook pour produire models/distilbert_tags/
uvicorn api:app --port 8000
```

La documentation interactive est sur http://localhost:8000/docs. Pour charger un modèle situé ailleurs, définir la variable d'environnement `MODEL_DIR`.

**Une question** : `POST /predict`

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "How to parse JSON in Python?"}'
```

```json
{"title": "How to parse JSON in Python?",
 "tags": ["python"],
 "top": [{"tag": "python", "score": 0.9926},
         {"tag": "javascript", "score": 0.0929},
         {"tag": "java", "score": 0.0897}]}
```

**Un lot** : `POST /predict/batch`, de 1 à 256 titres. Les prédictions sont renvoyées dans l'ordre des titres.

```bash
curl -X POST localhost:8000/predict/batch -H "Content-Type: application/json" \
     -d '{"titles": ["LINQ group by in C#", "How to center a div with CSS?"]}'
```

```json
{"predictions": [
  {"title": "LINQ group by in C#",
   "tags": ["c#", "linq"],
   "top": [{"tag": "c#", "score": 0.9786}, {"tag": "linq", "score": 0.8652}, {"tag": ".net", "score": 0.4685}]},
  {"title": "How to center a div with CSS?",
   "tags": ["css", "html"],
   "top": [{"tag": "css", "score": 0.9657}, {"tag": "html", "score": 0.6245}, {"tag": "javascript", "score": 0.3391}]}
]}
```

- `tags` contient les tags dont le score dépasse le seuil choisi en validation. La liste peut être vide.
- `top` contient les 3 tags les plus probables avec leur score.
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

- **Une question** : un titre donne les tags retenus et le top 3, avec une barre par score.
- **Lot de titres** : un titre par ligne, ou un fichier CSV avec une colonne `title` (sinon la première colonne est utilisée). Les titres sont envoyés à l'API par paquets de 32, avec une barre de progression. Les résultats s'affichent dans un tableau qu'on peut télécharger en CSV.
- **Barre latérale** : l'état de l'API, vérifié avec `GET /health`.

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

Le modèle n'est pas dans Git (voir plus haut). Le dossier exporté est publié sur le dépôt public [`Adezbraaaa/so-tags-distilbert`](https://huggingface.co/Adezbraaaa/so-tags-distilbert), et l'image de l'API le télécharge pendant le build (argument `HF_REPO`).

### Tenir dans 512 Mo de RAM

Une instance gratuite de Render a 512 Mo de mémoire. En float32, l'API en consommait environ 760.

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
docker build -f Dockerfile.api --build-arg HF_REPO=Adezbraaaa/so-tags-distilbert -t so-tags-api .
docker build -f Dockerfile.app -t so-tags-app .
docker run -d -p 8000:8000 --memory=512m so-tags-api
docker run -d -p 8501:8501 -e API_URL=http://host.docker.internal:8000 so-tags-app
```

### Déployer sur Render

1. Dans le tableau de bord Render : **New > Blueprint**, puis choisir ce dépôt GitHub. Render lit `render.yaml` et crée les services `so-tags-api` et `so-tags-app`.
2. Renseigner les deux variables demandées :
   - `HF_REPO` : `Adezbraaaa/so-tags-distilbert`
   - `API_URL` : l'URL publique de l'API, par exemple `https://so-tags-api.onrender.com`. Les instances gratuites n'ont pas accès au réseau privé de Render.
3. Chaque push sur `main` redéploie le service concerné. Le filtre `buildFilter` évite de reconstruire l'API quand seule la page change.

Sur le plan gratuit, un service s'endort après 15 minutes sans requête. Le premier appel suivant prend alors environ une minute.
