# 🏆 Conversion Rate Challenge - Data Science Weekly

Projet de machine learning visant à prédire si un visiteur du site [datascienceweekly.org](http://www.datascienceweekly.org) va s'abonner à la newsletter.

## 📋 Description du projet

Ce projet s'inscrit dans le cadre d'une compétition de type Kaggle. L'objectif est de construire un modèle prédictif permettant d'identifier les facteurs influençant la conversion des visiteurs en abonnés, et de proposer des recommandations pour améliorer le taux de conversion.

### Contexte

**Data Science Weekly** est une newsletter hebdomadaire curatée par des data scientists indépendants. Les créateurs souhaitent :
- Comprendre le comportement des visiteurs
- Prédire la probabilité d'abonnement d'un visiteur
- Identifier les leviers d'action pour améliorer le taux de conversion

### Métrique d'évaluation

**F1-Score** : métrique privilégiée en raison du fort déséquilibre des classes (~3% de conversions).

---

## 📊 Dataset

| Fichier | Lignes | Description |
|---------|--------|-------------|
| `conversion_data_train.csv` | 284,580 | Données d'entraînement (avec cible) |
| `conversion_data_test.csv` | 31,620 | Données de test (sans cible) |

### Variables

| Variable | Type | Description |
|----------|------|-------------|
| `country` | Catégorielle | Pays du visiteur (China, UK, Germany, US) |
| `age` | Numérique | Âge du visiteur |
| `new_user` | Binaire (0/1) | 1 si nouveau visiteur, 0 sinon |
| `source` | Catégorielle | Source de trafic (Direct, Ads, Seo) |
| `total_pages_visited` | Numérique | Nombre de pages consultées |
| **`converted`** | **Binaire (0/1)** | **Cible** : 1 si abonné, 0 sinon |

---

## 🗂️ Structure du projet

```
datascienceweekly_project/
│
├── conversion_data_train.csv          # Dataset d'entraînement
├── conversion_data_test.csv           # Dataset de test
├── 02-Conversion_rate_challenge.ipynb # Notebook principal
├── submission.csv                     # Fichier de prédictions
├── Contexte_projet.txt               # Contexte et consignes
└── README.md                         # Ce fichier
```

---

## 🚀 Installation et exécution

### Prérequis

```bash
Python 3.8+
```

### Librairies nécessaires

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Exécution

Ouvrir et exécuter le notebook Jupyter :

```bash
jupyter notebook 02-Conversion_rate_challenge.ipynb
```

---

## 📈 Méthodologie

Le projet est structuré en **4 parties** :

### Part 1 : EDA, Preprocessing & Baseline Model

**Exploration des données** :
- Analyse de la distribution de la cible (déséquilibre 96.77% / 3.23%)
- Visualisation des variables numériques et catégorielles
- Détection des outliers (âges > 80 ans)
- Matrice de corrélation

**Preprocessing** :
- Suppression des outliers d'âge
- One-Hot Encoding des variables catégorielles
- Train/Test split stratifié (80/20)
- Standardisation des features numériques

**Baseline** :
- Régression Logistique
- **F1-Score baseline : 0.7591**

---

### Part 2 : Amélioration du modèle

**Feature Engineering** :
- `pages_per_age` : engagement relatif
- `age_group` : tranches d'âge (young, adult, middle, senior)
- `high_engagement` : visiteur ayant consulté 7+ pages

**Comparaison de modèles** :
- Logistic Regression
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors

**Gestion du déséquilibre de classes** :
- Test de `class_weight='balanced'`

**Optimisation hyperparamètres** :
- GridSearchCV sur Gradient Boosting
- GridSearchCV sur Random Forest

**Résultats** :
- **Meilleur modèle : Gradient Boosting optimisé**
- **F1-Score optimisé : ~0.78-0.80** (selon exécution)
- Amélioration de **+3 à 5%** vs baseline

---

### Part 3 : Prédictions et soumission

**Preprocessing du test set** :
- Application des mêmes transformations que le train
- Alignement des colonnes avec `reindex()`
- Standardisation avec le même scaler

**Génération des prédictions** :
- Utilisation du GBM optimisé
- Export dans `submission.csv`

**Format du fichier de soumission** :
```csv
index,converted
0,0
1,0
2,1
...
```

---

### Part 4 : Analyse et recommandations

**Analyse des paramètres** :
- Feature importances du GBM
- Coefficients de la Régression Logistique
- Analyse croisée des variables

**Top 5 features les plus importantes** :
1. `total_pages_visited` (nombre de pages visitées)
2. `new_user` (ancien vs nouveau visiteur)
3. `age` (âge du visiteur)
4. `source_Seo` (source de trafic)
5. `country_*` (pays)

---

## 💡 Recommandations business

### 1. 📚 Maximiser l'engagement (nombre de pages visitées)

**Constat** : C'est la variable la plus importante. La conversion augmente fortement avec le nombre de pages consultées.

**Actions** :
- Améliorer le maillage interne (liens entre articles)
- Ajouter des suggestions "À lire aussi" en bas de page
- Proposer un pop-up d'inscription après 5+ pages visitées

---

### 2. 🔁 Cibler la rétention des anciens utilisateurs

**Constat** : Les anciens utilisateurs convertissent significativement plus que les nouveaux.

**Actions** :
- Mettre en place du retargeting pour faire revenir les visiteurs réguliers
- Envoyer des emails de relance aux visiteurs récurrents non abonnés
- Proposer du contenu exclusif pour les abonnés

---

### 3. 🌍 Adapter la stratégie par pays

**Constat** : Les taux de conversion varient selon les pays.

**Actions** :
- Localiser le contenu selon le pays
- Adapter les heures d'envoi par fuseau horaire
- Tester des messages d'inscription différents par région

---

### 4. 🎯 Optimiser les sources de trafic

**Constat** : Les visiteurs SEO convertissent mieux que les visiteurs Ads.

**Actions** :
- Analyser le ROI par source de trafic
- Investir dans le contenu organique (SEO)
- Adapter les landing pages selon la source

---

### 5. 👥 Cibler les tranches d'âge réceptives

**Constat** : Les jeunes visiteurs (<25 ans) montrent un taux de conversion plus élevé.

**Actions** :
- Adapter le ton et les sujets selon l'âge
- Utiliser les réseaux sociaux pour toucher les jeunes
- Proposer du contenu différencié (tutoriels vs analyses avancées)

---

## 📊 Résultats finaux

| Modèle | F1-Score | Amélioration |
|--------|----------|--------------|
| Baseline (Logistic Regression) | 0.7591 | - |
| **Gradient Boosting optimisé** | **~0.78-0.80** | **+3 à 5%** |
| Random Forest optimisé | ~0.76-0.78 | +1 à 3% |

**Paramètres optimaux du GBM** (exemple) :
```python
{
    'learning_rate': 0.1,
    'max_depth': 5,
    'min_samples_split': 2,
    'n_estimators': 200
}
```

---

## 📝 Livrables

✅ **Figures EDA** : 10+ visualisations (distributions, boxplots, heatmaps, analyses croisées)
✅ **Modèle entraîné** : Gradient Boosting avec F1-Score, matrice de confusion, classification report
✅ **Fichier de soumission** : `submission.csv` (31,620 prédictions)
✅ **Analyse & recommandations** : 5 leviers d'action détaillés avec actions concrètes

---

## 🛠️ Technologies utilisées

- **Python 3.x**
- **pandas** : manipulation de données
- **numpy** : calculs numériques
- **matplotlib / seaborn** : visualisations
- **scikit-learn** : machine learning (LogReg, RF, GBM, GridSearchCV)

---

## 📚 Ressources

- [Kaggle Competitions](https://www.kaggle.com/competitions)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Handling Imbalanced Data](https://imbalanced-learn.org/)
