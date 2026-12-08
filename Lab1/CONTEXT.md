# Contexte : suggestion de tags Stack Overflow

Glossaire du domaine du POC (TP1 – From POC to Prod).

- **Post** : une question Stack Overflow, identifiée par `post_id`. Elle a un titre et de 1 à 5 tags.
- **Tag** : étiquette thématique attachée à un post (ex. `php`, `c#`). Un post en a plusieurs ; `tag_position` donne leur ordre.
- **Tag principal** : le tag en position 0 d'un post.
- **Tags retenus** : les 50 tags les plus fréquents du jeu de données ; les autres sont ignorés.
- **Suggestion de tags** : la tâche. À partir du titre d'un post, proposer ses tags (multi-label).
- **Baseline** : suggestion naïve qui propose toujours les mêmes tags les plus fréquents.
- **Critères de succès** : les modèles ML et DL battent nettement la baseline en F1 micro.
