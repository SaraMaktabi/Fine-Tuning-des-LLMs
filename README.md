# Fine-tuning d'un LLM avec LoRA

Activité Pratique N° 6 : adapter `Qwen/Qwen2.5-1.5B-Instruct` pour classer une description de tâche et répondre par un objet JSON.

```
"L'application plante au démarrage sur Android 14"
        → {"categorie": "bug", "priorite": "haute", "bloquant": true}
```

## Contenu

| Fichier | Rôle |
|---|---|
| [`activite_pratique_6.ipynb`](activite_pratique_6.ipynb) | notebook exécuté, avec les résultats et les analyses |
| [`ETAPES.md`](ETAPES.md) | étapes de l'activité |
| `train.jsonl` | 24 exemples d'entraînement |
| `val.jsonl` | 7 exemples de validation |

## Démarche

1. Évaluer le modèle de base sur `val.jsonl`.
2. Entraîner un adaptateur LoRA sur `train.jsonl`, l'enregistrer et le recharger.
3. Réévaluer avec les mêmes critères et comparer.
4. Fusionner l'adaptateur avec le modèle de base et vérifier le résultat.

## Résultats

Scores sur les 7 exemples de validation, réponse brute lue directement comme du JSON :

| Métrique | Base | LoRA | Fusionné |
|---|---|---|---|
| JSON valide | 2/7 | 7/7 | 7/7 |
| `categorie` | 1/7 | 6/7 | 6/7 |
| `priorite` | 1/7 | 6/7 | 6/7 |
| `bloquant` | 2/7 | 6/7 | 6/7 |
| Trois champs corrects | 0/7 | 5/7 | 5/7 |

Avec 7 exemples de validation, ces scores indiquent une tendance, pas une mesure précise.

## Exécution

```
pip install torch transformers peft trl datasets accelerate matplotlib ipykernel
```

Ouvrir ensuite `activite_pratique_6.ipynb` et exécuter toutes les cellules. L'entraînement a pris 27,5 minutes sur CPU.

L'adaptateur et le modèle fusionné ne sont pas dans le dépôt à cause de leur taille. Le notebook les recrée dans `adaptateur/` et `modele_fusionne/`.
