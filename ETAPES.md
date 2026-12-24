# Activité Pratique N° 6 : Fine-tuning des LLMs

**But** : adapter `Qwen/Qwen2.5-1.5B-Instruct` avec LoRA pour qu'il transforme une description de tâche en JSON.

```
"L'application plante au démarrage sur Android 14"
        → {"categorie": "bug", "priorite": "haute", "bloquant": true}
```

Le code se trouve dans `activite_pratique_6.ipynb`.

## Les données

| Fichier | Exemples | Usage |
|---|---|---|
| `train.jsonl` | 24 | entraînement |
| `val.jsonl` | 7 | évaluation avant et après le fine-tuning |

Chaque ligne contient trois messages : `system` (la consigne), `user` (la tâche) et `assistant` (le JSON attendu).

Deux différences avec l'énoncé :
- le fichier `validation.jsonl` s'appelle ici `val.jsonl` ;
- le champ `category` s'appelle `categorie` dans les données. On garde `categorie`, car c'est ce nom que la consigne système demande au modèle.

## Étape 0 : Préparation

1. Installer `torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`.
2. Charger les deux fichiers JSONL et vérifier leur contenu.
3. Écrire deux fonctions utilisées dans toute la suite :
   - `predire` : applique le chat template et génère la réponse sans échantillonnage (résultat reproductible) ;
   - `evaluer` : calcule les métriques.

**Métriques**

| Métrique | Question posée |
|---|---|
| JSON valide | la réponse brute est-elle lisible par `json.loads` ? |
| `categorie`, `priorite`, `bloquant` | le champ est-il correct ? |
| Correspondance exacte | les trois champs sont-ils corrects à la fois ? |

Un JSON entouré de balises Markdown compte comme invalide. On calcule donc aussi une version **tolérante**, qui retire ces balises avant la lecture. Elle permet de distinguer les erreurs de format des erreurs de classification.

## Étape 1 : Évaluation du modèle de base

1. Charger le modèle et son tokenizer.
2. L'évaluer sur `val.jsonl`, sans aucun entraînement.
3. Conserver les scores : c'est la référence à battre.

## Étape 2 : Fine-tuning SFT avec LoRA

1. **Préparer les données** : séparer `prompt` (system + user) et `completion` (assistant), pour que la loss porte seulement sur la réponse.
2. **Configurer LoRA** : `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, sur toutes les couches linéaires. Les poids d'origine restent gelés.
3. **Entraîner** avec `SFTTrainer` : 5 epochs, learning rate `2e-4`, batch effectif de 8.
4. **Suivre les courbes** : si la loss de validation remonte alors que celle d'entraînement baisse, il y a surapprentissage.
5. **Enregistrer l'adaptateur** dans `./adaptateur`.
6. **Recharger** le modèle de base depuis zéro, puis y greffer l'adaptateur.
7. **Réévaluer** sur `val.jsonl` avec la même fonction qu'à l'étape 1.
8. **Comparer** les scores avant et après.
9. **Fusionner** l'adaptateur dans le modèle de base avec `merge_and_unload()` et sauvegarder dans `./modele_fusionne`.
10. **Vérifier** le modèle fusionné en le rechargeant sans PEFT : ses scores doivent être proches de ceux de l'étape 7.

## Fichiers produits

| Élément | Contenu |
|---|---|
| `activite_pratique_6.ipynb` | le notebook exécuté |
| `adaptateur/` | les poids LoRA |
| `modele_fusionne/` | le modèle complet, utilisable sans PEFT (non versionné, trop lourd pour Git) |

## Résultats obtenus

Lecture stricte, sur les 7 exemples de validation :

| Métrique | Base | LoRA | Fusionné |
|---|---|---|---|
| JSON valide | 2/7 | 7/7 | 7/7 |
| `categorie` | 1/7 | 6/7 | 6/7 |
| `priorite` | 1/7 | 6/7 | 6/7 |
| `bloquant` | 2/7 | 6/7 | 6/7 |
| Correspondance exacte | 0/7 | 5/7 | 5/7 |

L'entraînement a duré 27,5 minutes sur CPU. L'analyse détaillée est dans le notebook.
