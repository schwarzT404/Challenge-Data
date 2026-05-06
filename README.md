# Random Forest — détection de gaz toxiques (challenge Data ENS)

Notebook explicatif pour le challenge **[Challenge Data ENS — n°156](https://challengedata.ens.fr/participants/challenges/156/)** : détection / identification de gaz toxiques (industrie, conflits) à partir de capteurs handheld.

## Contexte (énoncé)

Détection de gaz toxiques, importance pour la sécurité ; appareils portables en temps réel ; le machine learning doit faciliter l’ajout de nouveaux gaz. **Mieux vaut une vraie alarme** (gaz présent) que de rater un danger, même si les fausses alarmes sont gênantes — la **métrique** du challenge reflète cette priorité. Les **modèles simples / compacts** sont pertinents pour un déploiement réel ; la **taille du modèle ne fait pas partie de la métrique**.

→ Ce dépôt documente une approche **pédagogique** : pipeline complet (humidité train/test, feature engineering, ensemble RF + Extra-Trees). Le modèle est volontairement riche en arbres ; l’énoncé rappelle qu’un **déploiement compact** reste un objectif produit distinct de la métrique du challenge.

## Modèle (aperçu)

- **3 × Random Forest** (seeds différentes) + **2 × Extra-Trees** (`max_depth` illimité pour l’ET).
- **Régression multi-sorties** (`MultiOutputRegressor`) : 23 concentrations `c01`–`c23`.
- **Rebalancing** sur **Humidity** (alignement train → test, zone de transition documentée).
- **13 → ~84 features** (polynômes, ratios, stats de groupe, interactions).

Fichier : `Random-Forest.ipynb`

Script autonome (même pipeline RF-8 simplifié, sans notebook) : `Random-forest.py`  
→ soumissions dans `submissions/Random-forest_<timestamp>.csv`.

## Environnement Python (venv)

Depuis la racine de ce dossier :

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

- **`requirements.txt`** : paquets **nécessaires au notebook** (versions épinglées pour une exécution reproductible).
- **`pip_list_venv.txt`** / **`pip_freeze_venv.txt`** : instantanés optionnels d’un environnement de développement (liste complète des paquets si tu veux coller à une machine de référence).

## Données

Fichiers attendus dans un répertoire `data/` :

- `x_train_T9QMMVq.csv`
- `y_train_R0MqWmu.csv`
- `x_test_9F13O5s.csv`

Lance Jupyter depuis ce dossier (avec `data/` à côté) ou depuis un parent contenant `data/` — le notebook résout le chemin automatiquement.

## Licence / usage

À adapter selon ton cours ou ton dépôt principal.
