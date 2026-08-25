# Conversion Rate Challenge — Data Science Weekly

Prédire l'abonnement à la newsletter [datascienceweekly.org](http://www.datascienceweekly.org)
à partir de cinq informations sur la visite, puis en tirer des leviers d'action pour améliorer
le taux de conversion.

Compétition de type Kaggle. Métrique d'évaluation imposée : **F1-score sur la classe positive**.

---

## Résultat

| | F1 (validation) |
|---|---|
| Baseline — régression logistique, seuil par défaut 0.5 | 0.7671 |
| **Modèle retenu — régression logistique, seuil 0.40** | **0.7743** |
| Gain | **+0.0072** |

Modèle livré : réentraîné sur les 284 580 lignes du train, seuil de décision 0.39 recalculé en
cross-validation sur l'intégralité du jeu. **F1 en cross-validation : 0.7704.**

`submission.csv` contient les 31 620 prédictions au format attendu (`index,converted`), validées
par cinq assertions en fin de notebook.

---

## Ce que ce projet montre

**Le seuil de décision est le principal levier sur le F1, pas le choix de l'algorithme.**

C'est le résultat central, et il est contre-intuitif. Après avoir comparé quatre familles de
modèles et tiré vingt jeux d'hyperparamètres sur un gradient boosting, c'est une **régression
logistique sans aucun réglage** qui l'emporte — simplement parce que son seuil de décision a été
choisi pour maximiser le F1 plutôt que laissé à 0.5.

La raison est structurelle : `predict()` applique un seuil de 0.5, qui maximise l'*accuracy*.
Avec 3,23 % de positifs et un F1 comme métrique, ce seuil produit un modèle trop conservateur
(précision 0.86, rappel 0.68) alors que le F1 se maximise lorsque les deux s'équilibrent.

| Modèle | CV F1 (seuil 0.5) | CV F1 (seuil réglé) | Seuil | Val F1 (seuil réglé) | PR-AUC |
|---|---|---|---|---|---|
| **Régression logistique** | 0.7613 | **0.7701** | 0.40 | **0.7743** | 0.8484 |
| HistGradientBoosting optimisé | 0.7617 | 0.7683 | 0.41 | 0.7741 | 0.8460 |
| HistGradientBoosting | 0.7599 | 0.7646 | 0.38 | 0.7724 | 0.8433 |
| KNN | 0.7386 | 0.7386 | 0.40 | 0.7452 | 0.7258 |
| Random Forest | 0.7348 | 0.7380 | 0.35 | 0.7447 | 0.7808 |

Le modèle est **sélectionné sur le F1 en cross-validation du train**, jamais sur le jeu de
validation — qui ne sert qu'à mesurer, avec un seuil déjà figé.

---

## Mesurer le bruit avant d'annoncer une amélioration

Avant toute comparaison, le notebook réexécute la même baseline en ne faisant varier que la
graine du découpage train/validation :

```
graine =    0  ->  F1 = 0.7546        graine =   42  ->  F1 = 0.7671
graine =    1  ->  F1 = 0.7594        graine =  123  ->  F1 = 0.7532
graine =    7  ->  F1 = 0.7614        graine = 2024  ->  F1 = 0.7660

Étendue : 0.0139
```

Le même modèle, sur les mêmes données, varie de **0.0139** selon le seul découpage. Deux
conséquences appliquées dans tout le notebook :

- Comparer des modèles évalués sur des découpages différents n'a pas de sens en dessous de cet
  écart. Toutes les comparaisons passent donc par une cross-validation 5-fold avec des **folds
  identiques pour tous les modèles** (`StratifiedKFold` partagé).
- Comparer deux configurations sur le *même* découpage est une comparaison **appariée** : le
  bruit s'annule et des écarts plus petits deviennent interprétables. C'est le cas du gain de
  seuil, confirmé à la fois en cross-validation (+0.0088) et sur la validation (+0.0072).

À cette aune : Random Forest et KNN sont **réellement** en retrait (écart de 0.032, bien
au-delà du bruit) ; la régression logistique et le boosting sont, eux, **indiscernables** en
pouvoir discriminant — leurs PR-AUC sont de 0.848 et 0.843.

---

## Ce qui a été testé et écarté

Documenter les impasses fait partie du résultat.

**`class_weight="balanced"` — écarté.** Le F1 chute à 0.5134 (régression logistique). Le rappel
monte à 0.95 mais la précision s'effondre à 0.35. Pondérer la classe minoritaire par ~30 revient
à sur-corriger très au-delà de l'optimum ; le F1, moyenne harmonique, pénalise fortement ce
déséquilibre. Le réglage du seuil fait le même travail, en continu et en visant directement la
métrique évaluée.

**Feature engineering — écarté, par ablation.** `pages_per_age` corrèle à 0.55 avec la cible,
ce qui semblait prometteur. Testé avec et sans, sur deux familles de modèles :

| Modèle | CV F1 sans | CV F1 avec | Val F1 sans | Val F1 avec |
|---|---|---|---|---|
| Régression logistique | 0.7701 | 0.7693 | 0.7743 | 0.7711 |
| HistGradientBoosting | 0.7646 | 0.7645 | 0.7724 | 0.7655 |

Effet nul à légèrement négatif. C'est une transformation **déterministe de deux variables déjà
présentes** : elle reformule l'information, elle n'en ajoute pas. Le même raisonnement écarte
`high_engagement` (seuil qui serait choisi en regardant la cible — fuite par sélection) et
`age_group` (une discrétisation détruit de l'information plutôt qu'elle n'en crée).

**Le modèle final utilise les 5 variables d'origine.**

---

## Données

| Fichier | Lignes | Contenu |
|---|---|---|
| `conversion_data_train.csv` | 284 580 | Variables explicatives + cible |
| `conversion_data_test.csv` | 31 620 | Variables explicatives seules |

| Variable | Type | Description |
|---|---|---|
| `country` | Catégorielle | China, Germany, UK, US |
| `age` | Numérique | Âge du visiteur (17 à 123) |
| `new_user` | Binaire | 1 = première visite |
| `source` | Catégorielle | Ads, Direct, Seo |
| `total_pages_visited` | Numérique | Pages consultées pendant la session |
| **`converted`** | **Binaire** | **Cible** — 3,23 % de positifs |

**Deux points relevés à l'exploration :**

- **94,4 % de doublons exacts (268 769 lignes) — conservés.** Avec cinq variables de très faible
  cardinalité, les collisions sont mécaniques. Chaque ligne est une **visite distincte**, pas un
  enregistrement dupliqué. Les supprimer détruirait la pondération des profils fréquents.
- **Deux âges aberrants** (111 et 123 ans). Plafonnés à 80 ans — et **le même plafonnement est
  appliqué au test**, pour que la transformation soit strictement identique des deux côtés. Le
  test ne contient d'ailleurs aucun âge supérieur à 69.

---

## Méthode

L'ensemble du preprocessing est encapsulé dans un **`Pipeline` scikit-learn** :

```
FunctionTransformer(plafonnement de l'âge)
  └─ ColumnTransformer
       ├─ StandardScaler        → age, total_pages_visited
       ├─ OneHotEncoder         → country, source   (drop="first", handle_unknown="ignore")
       └─ passthrough           → new_user
  └─ LogisticRegression
```

Le jeu de test subit donc *exactement* les mêmes transformations que le train, sans
réimplémentation manuelle. `OneHotEncoder` est préféré à `pd.get_dummies` : appliqué séparément
au test, `get_dummies` peut produire des colonnes différentes et impose un réalignement manuel
qui masque silencieusement les divergences.

**Protocole de choix du seuil.** Le seuil est sélectionné sur les probabilités *out-of-fold* de
la cross-validation du train (`cross_val_predict`), jamais sur le jeu de validation — qui serait
sinon utilisé à la fois pour choisir et pour mesurer, rendant la performance annoncée optimiste.

**Modèle final.** Une fois le modèle et le seuil choisis, le pipeline est **réentraîné sur 100 %
du train** (284 580 lignes) et le seuil recalculé en cross-validation sur ce même jeu complet.
Se priver de 20 % des données une fois le choix fait serait une perte sèche.

**Contrôle du surapprentissage :** F1 train 0.7698 contre F1 validation 0.7743 — l'écart est
négatif et négligeable devant le bruit de découpage.

---

## Recommandations

### 1. Diagnostiquer le trafic chinois

**24 % du trafic, 0,13 % de conversion** — 48 fois moins que l'Allemagne.

```
Germany  : 6,24 %   (n =  11 692)
UK       : 5,25 %   (n =  43 640)
US       : 3,79 %   (n = 160 124)
China    : 0,13 %   (n =  69 122)   <- 69 122 visites, 90 conversions
```

C'est de loin l'écart le plus important du jeu de données, et le seul dont l'ordre de grandeur
justifie une action prioritaire. Les données disponibles ne permettent pas de trancher entre
plusieurs explications, qui appellent des actions très différentes :

| Hypothèse | Test | Action si confirmée |
|---|---|---|
| Barrière de langue | Segmenter par langue du navigateur | Version localisée |
| Formulaire techniquement bloqué | Tester le tunnel d'inscription depuis une IP chinoise | Héberger les ressources critiques localement |
| Trafic non humain | Analyser les logs : user-agents, temps par page | Exclure du reporting, revoir l'achat de trafic |
| Audience non pertinente | Comparer les pages d'entrée aux autres pays | Réallouer le budget d'acquisition |

**Commencer par le test technique du tunnel d'inscription** : c'est le moins coûteux, et un
formulaire cassé expliquerait à lui seul un taux de 0,13 %.

### 2. Activer les visiteurs récurrents

Les anciens visiteurs convertissent à **7,19 %** contre **1,41 %** pour les nouveaux — **5,1×
plus**, sur 89 512 et 195 066 visites respectivement.

Contrairement au nombre de pages visitées, `new_user` **est manipulable** : on peut agir sur le
fait qu'un visiteur revienne. C'est le levier le plus directement exploitable du modèle.
Retargeting des visiteurs non abonnés déjà venus, contenu sérialisé qui crée une raison de
revenir.

### 3. Utiliser le modèle en ciblage, pas comme explication causale

`total_pages_visited` domine tout — 0.73 de perte de F1 si on la brouille, contre 0.05 pour la
variable suivante :

```
total_pages_visited   0.7318
country               0.0548
new_user              0.0522
age                   0.0206
source                0.0016
```

**Mais ce n'est pas un levier d'action.** C'est une *mesure de l'intention* du visiteur. Un
lecteur qui consulte 15 pages s'abonne parce qu'il était déjà intéressé, pas parce que la
quinzième page l'a convaincu. Forcer artificiellement la navigation ne produirait pas de
conversions : la corrélation observée ne se transpose pas en causalité.

Deux usages légitimes :
- **Ciblage temps réel** — le modèle calcule un score pendant la session, l'invitation à
  s'abonner se déclenche au franchissement du seuil retenu. Le modèle *repère* l'intention, il
  ne l'explique pas.
- **Mesure de l'effet des contenus** — identifier les articles qui génèrent effectivement de la
  profondeur de navigation, puis tester leur effet par **A/B test**, seul protocole capable
  d'établir une causalité.

### 4. Ne pas investir sur la source de trafic

```
Ads      : 3,48 %   (n =  80 026)
Seo      : 3,29 %   (n = 139 476)
Direct   : 2,78 %   (n =  65 076)
```

**0,70 point** d'écart entre les trois sources, et une importance par permutation de 0.0016 —
la plus faible de toutes les variables. Contrairement à une intuition courante, ce n'est pas le
SEO qui convertit le mieux ici mais les publicités, et l'écart est de toute façon trop faible
pour orienter une décision.

### 5. Collecter de nouvelles variables

Le plafond de performance atteint (F1 ≈ 0,77) tient au **contenu informationnel des cinq
variables disponibles**, pas au choix de l'algorithme — c'est ce que montre la convergence de
tous les modèles testés. Pour aller au-delà : temps passé et profondeur de scroll, catégories
des articles consultés, appareil et canal d'entrée, historique multi-sessions.

---

## Structure du projet

```
├── 02-Conversion_rate_challenge.ipynb   # Notebook principal (exécutable de bout en bout)
├── conversion_data_train.csv            # Données d'entraînement
├── conversion_data_test.csv             # Données de test
├── submission.csv                       # Prédictions (31 620 lignes)
├── model.joblib                         # Pipeline complet + seuil (non versionné)
├── requirements.txt                     # Versions épinglées
└── README.md
```

## Installation et exécution

```bash
pip install -r requirements.txt
jupyter notebook 02-Conversion_rate_challenge.ipynb
```

`Kernel > Restart & Run All` exécute l'intégralité du notebook en **quelques minutes** (4 à 13
selon la charge de la machine), contre plusieurs heures pour une recherche exhaustive :
`HistGradientBoostingClassifier` et `RandomizedSearchCV` (20 tirages) plutôt qu'un
`GridSearchCV` complet sur `GradientBoostingClassifier`.

Le pipeline entraîné et son seuil sont sauvegardés dans `model.joblib` : régénérer une soumission
ne nécessite pas de réentraîner.

```python
import joblib, pandas as pd
saved = joblib.load("model.joblib")
proba = saved["pipeline"].predict_proba(df)[:, 1]
predictions = (proba >= saved["threshold"]).astype(int)
```

## Stack

Python 3.13 · pandas 2.3 · numpy 2.3 · scikit-learn 1.7 · matplotlib 3.10 · seaborn 0.13
