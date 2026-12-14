# Suggestion de tags Stack Overflow

Glossaire du projet : proposer les tags d'une question Stack Overflow à partir de son texte.

## Données

**Post** :
Une question Stack Overflow, identifiée par `post_id`. Elle a un titre, un corps et de 1 à 5 tags.
_Éviter_ : message, réponse

**Corps** :
Le texte de la question sous son titre. Il est facultatif pour la suggestion.
_Éviter_ : description, body

**Tag** :
Étiquette thématique attachée à un post (ex. `php`, `c#`).
_Éviter_ : catégorie, label

**Tag principal** :
Le premier tag d'un post.

**Vrais tags** :
Les tags choisis par l'auteur du post, par opposition aux tags suggérés.

**Tags retenus** :
Les tags les plus fréquents du jeu de données, les seuls que le modèle peut suggérer : 50 pour le modèle v1, 200 pour le modèle v2.

**Bibliothèque de questions** :
Ensemble de posts réels, jamais vus à l'entraînement, dans lequel la page tire une question au hasard.

**Test 2010** :
Le jeu de test du POC, composé de posts de début 2010. Il sert à comparer v1 et v2.

**Test toutes années** :
Le jeu de test du modèle v2, composé de posts de 2008 à 2022.

## Suggestion

**Suggestion de tags** :
La tâche : à partir du titre d'un post, et de son corps s'il est fourni, proposer ses tags (multi-label).

**Score** :
La confiance du modèle dans un tag, de 0 à 100 %. Chaque tag a son score, et leur somme ne fait pas 100 %.

**Seuil de décision** :
Le score à partir duquel un tag est suggéré, choisi sur la validation et livré avec le modèle.

**Seuil d'affichage** :
Le score sous lequel la page masque un tag. L'utilisateur le règle ; il vaut au départ le seuil de décision.

**Explication** :
Pour un tag, l'influence de chaque mot du titre : la baisse du score quand on retire ce mot.

**Baseline** :
Suggestion naïve qui propose toujours les mêmes tags les plus fréquents.
