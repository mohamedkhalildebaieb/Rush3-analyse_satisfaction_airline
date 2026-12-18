# Analyse de la satisfaction des passagers aériens

Projet d’analyse de données et de machine learning consacré à la satisfaction des passagers d’une compagnie aérienne. L’objectif est double : comprendre les facteurs associés à l’expérience passager et évaluer si des informations connues avant ou pendant le voyage peuvent aider à repérer les passagers susceptibles d’être neutres ou insatisfaits.

> Projet personnel réalisé dans une démarche de portfolio. Les résultats décrivent les données étudiées et ne constituent pas une preuve de causalité.

## Objectifs

- Explorer les profils de passagers et leur niveau de satisfaction.
- Étudier les notes attribuées à 14 services et repérer des points d’amélioration potentiels.
- Segmenter les passagers selon leurs évaluations de services avec K-Means.
- Comparer des modèles de classification pour anticiper l’insatisfaction à partir de variables disponibles au moment du voyage.
- Comparer les modèles dans un scénario opérationnel où seuls 10 % des passagers peuvent être contactés.
- Illustrer l’impact économique potentiel à partir d’hypothèses explicites.

## Données

Le projet utilise deux fichiers CSV placés à la racine du dépôt :

- `train.csv` : 103 904 lignes et 24 colonnes, utilisé pour l’analyse et le développement des modèles.
- `test.csv` : fichier de test fourni avec le jeu de données. Le notebook le réserve à une évaluation finale, mais les résultats présentés ici proviennent du jeu de validation extrait de `train.csv` ; le fichier de test n’est pas évalué dans les résultats affichés.

Les colonnes couvrent notamment l’âge, le genre, le type de client, le type de voyage, la classe, la distance, les retards, les évaluations des services et la variable cible `satisfaction`. La provenance exacte du jeu de données n’est pas précisée dans le notebook.

## Méthodologie

### 1. Contrôle et exploration

- Vérification des dimensions, doublons et valeurs manquantes.
- Analyse de la répartition des classes : 56,67 % de passagers « neutral or dissatisfied » et 43,33 % de passagers « satisfied » dans `train.csv`.
- Étude des profils, des retards et des distances en lien avec la satisfaction.
- Analyse des notes de 1 à 5 sur les 14 services. Les notes égales à zéro sont traitées comme des réponses absentes pour ces analyses.
- Identification de combinaisons profil/service présentant une part élevée de notes faibles, avec des seuils minimums d’effectif pour éviter de mettre en avant de petits groupes.

### 2. Segmentation par K-Means

Les 14 notes de service sont utilisées pour créer des groupes de profils d’expérience. Les valeurs zéro sont remplacées par des valeurs manquantes, puis imputées par la médiane. Le choix de K est examiné avec la méthode du coude et le score de silhouette ; le notebook retient K=2 pour décrire deux profils globaux.

### 3. Prédiction opérationnelle

La cible est `satisfaction`. La prédiction utilise sept variables disponibles avant ou pendant le voyage : type de client, âge, type de voyage, classe, distance et retards au départ et à l’arrivée. Les 14 notes de service ne sont volontairement pas utilisées dans cette tâche, car elles ne sont connues qu’après l’expérience du passager. Le genre est également exclu du modèle opérationnel.

Une séparation stratifiée 80/20 est appliquée à `train.csv` (random state 42). Le prétraitement est intégré aux pipelines : imputation médiane et standardisation des variables numériques ; imputation par la modalité la plus fréquente et encodage one-hot des variables catégorielles.

Modèles comparés :

- baseline `DummyClassifier` (classe majoritaire) ;
- régression logistique ;
- Random Forest de 100 arbres.

### 4. Scénario de contact et estimation économique

Les modèles sont aussi évalués en classant les passagers par probabilité estimée d’insatisfaction et en sélectionnant les 10 % les plus à risque. Une règle métier simple (« Eco + Personal Travel ») et une sélection aléatoire servent de comparaisons.

L’estimation économique du notebook repose sur des hypothèses illustratives : coût d’intervention de 40 €, revenu futur de 600 €, taux de non-retour d’un tiers et taux de récupération de 50 %. Cela correspond à 100 € de valeur récupérée par passager insatisfait correctement ciblé, avant déduction du coût de contact. Ces montants ne sont pas des gains observés ni une prévision financière validée.

## Résultats principaux

### Modèles de classification

| Modèle | Accuracy | F1 insatisfaits/neutres | F1 satisfaits |
|---|---:|---:|---:|
| Baseline classe majoritaire | 56,67 % | 0,72 | 0,00 |
| Régression logistique | **78,67 %** | **0,81** | **0,76** |
| Random Forest | 76,79 % | 0,80 | 0,73 |

La régression logistique obtient la meilleure accuracy et les meilleurs F1 parmi les modèles testés sur la validation. Le score de la baseline est trompeur pris seul : elle prédit toujours la classe majoritaire et ne détecte aucun passager satisfait.

### Limite de 10 % de contacts

| Approche | Contacts | Passagers insatisfaits détectés | Précision parmi les contacts | Part de tous les insatisfaits détectée |
|---|---:|---:|---:|---:|
| Sélection aléatoire (attendu) | 2 078 | ~1 178 | 56,7 % | 10,0 % |
| Règle métier Eco + voyage personnel | 2 078 | 1 891 | 91,0 % | 16,1 % |
| Régression logistique | 2 078 | **1 966** | **94,6 %** | **16,7 %** |
| Random Forest | 2 078 | 1 883 | 90,6 % | 16,0 % |

Dans ce scénario de validation, la régression logistique classe le mieux les passagers à contacter. Avec les hypothèses économiques ci-dessus, le gain net attendu calculé par le notebook est de 113 480 € pour cette sélection. Il s’agit d’une simulation basée sur les hypothèses, pas d’un résultat commercial réel.

### Segmentation et facteurs associés

- K-Means avec K=2 distingue un groupe aux notes globalement plus élevées (63,93 % satisfaits) et un groupe aux notes plus faibles (83,48 % neutres ou insatisfaits). Le score de silhouette pour K=2 est de 0,1841, ce qui indique une séparation limitée : les groupes sont à interpréter comme des profils exploratoires.
- Dans le modèle explicatif Random Forest qui inclut les 14 notes de service, les variables les plus importantes sont `Online boarding`, `Inflight wifi service`, `Class_Business` et le type de voyage. Cette analyse sert à décrire les associations dans les données ; l’importance des variables n’établit pas de relation causale.
- Le sous-groupe `Personal Travel` en classe `Eco` présente un taux d’insatisfaction de 89,60 % dans l’analyse de règles métier du notebook.

## Structure du dépôt

```text
.
├── analyse_satisfaction_airline.ipynb  # analyses, graphiques et modèles
├── train.csv                           # données d'entraînement
├── test.csv                            # données de test fournies
└── README.md
```

## Installation et exécution

Environnement Python recommandé : Python 3.10 ou supérieur.

```bash
python -m venv .venv
```

Sous Windows :

```powershell
.venv\Scripts\Activate.ps1
```

Sous macOS/Linux :

```bash
source .venv/bin/activate
```

Installer les dépendances utilisées dans le notebook :

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Lancer Jupyter depuis le dossier contenant le notebook et les fichiers CSV :

```bash
jupyter notebook analyse_satisfaction_airline.ipynb
```

Le notebook contient actuellement un chemin local absolu pour charger `train.csv`. Pour l’exécuter depuis un autre ordinateur, remplacer ce chemin par un chemin relatif, par exemple `pd.read_csv("train.csv", index_col=0)`. Les versions exactes des bibliothèques n’étant pas fixées dans le projet, les résultats peuvent légèrement varier selon l’environnement.

## Compétences mobilisées

Python · pandas · NumPy · visualisation avec Matplotlib et Seaborn · préparation des données avec scikit-learn · classification supervisée · clustering K-Means · évaluation par F1, accuracy et précision/rappel à seuil de capacité · analyse métier et scénarios économiques.

## Limites et pistes d’amélioration

- Le fichier `test.csv` n’est pas utilisé dans les résultats documentés ; une évaluation finale sur ce jeu permettrait de mieux mesurer la généralisation.
- Les performances sont mesurées sur une validation aléatoire issue du même jeu, pas sur une période future ou un échantillon externe.
- Les hypothèses économiques doivent être validées par des données réelles avant tout usage décisionnel.
- La prédiction repose sur des variables de profil et de voyage ; examiner les biais, la stabilité des résultats et les implications de confidentialité avant toute mise en production.
- Les notes de service sont utilisées dans l’analyse exploratoire et le modèle explicatif, mais pas dans la prédiction opérationnelle.
