# Projet de fin d'année prédiction du cancer du sein
# Prédiction du cancer du sein — Projet de fin d'année 2025-2026

Modèle d'aide à la décision pour distinguer les tumeurs **bénignes** et **malignes** à partir de mesures de biopsie (dataset *Breast Cancer Wisconsin (Diagnostic)*, 569 patients, 30 variables).

La métrique prioritaire est le **rappel sur la classe Maligne** : en contexte médical, manquer un cancer (faux négatif) est plus grave qu'une fausse alerte.

## Contenu

| Étape | Description |
| --- | --- |
| 1. EDA | Distribution des classes, corrélations, histogrammes, boxplots |
| 2. Sélection de variables | Colinéarité, Forward / Backward, LASSO optimisé par validation croisée |
| 3. Modélisation | Régression logistique, Random Forest, Gradient Boosting, SVM, KNN |
| 4. Optimisation | GridSearchCV orienté rappel Maligne |
| 5. Seuil de décision | Seuil choisi en validation croisée pour viser un rappel Maligne ≥ 0.98 |
| 6. Dashboard | Matrice de confusion, ROC, importance des variables, analyse du seuil |
| 7. Explicabilité | Valeurs SHAP : effet global des variables et explication d'un cas individuel |

## Lancer le notebook

```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/pfafinal.ipynb
```

Le dataset est chargé directement avec `sklearn.datasets.load_breast_cancer()` : aucun fichier de données à télécharger.

## Dashboard interactif

![Dashboard — analyse d'une tumeur](figures/app_analyse_cas.png)

Application Streamlit construite sur le modèle retenu (régression logistique, 5 variables, seuil P(Malin) ≥ 0.295) :

- **Analyser une tumeur** : saisie des 5 mesures, probabilité de malignité et graphe SHAP qui montre ce que chaque mesure apporte à la décision ;
- **Choisir le seuil** : un curseur montre en direct le compromis entre cancers manqués et fausses alertes (matrice de confusion, rappel, précision), sur le jeu de test ou en validation croisée ;
- **Prédictions par lot** : chargement d'un CSV (format scikit-learn ou Kaggle, séparateur `,` ou `;`), téléchargement des résultats, et évaluation automatique si le fichier contient le diagnostic (`diagnosis` M/B ou `target`) ;
- **Le modèle** : rappel de la méthode et des performances.

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501. Le modèle entraîné est enregistré dans `models/modele_cancer.joblib` et chargé au démarrage ; s'il manque ou n'est pas compatible avec votre version de scikit-learn, il est réentraîné automatiquement (quelques secondes). Pour le réentraîner à la main :

```bash
python modele.py
```

![Dashboard — choix du seuil](figures/app_choix_seuil.png)

## Structure

```
├── notebooks/pfafinal.ipynb   # notebook principal
├── app.py                     # dashboard Streamlit
├── modele.py                  # entraînement et sauvegarde du modèle
├── models/                    # modèle entraîné (joblib)
├── .streamlit/config.toml     # thème du dashboard
├── figures/                   # graphes exportés par le notebook
├── requirements.txt
└── README.md
```

## Données

W. N. Street, W. H. Wolberg, O. L. Mangasarian (1993), *Nuclear feature extraction for breast tumor diagnosis*. Dataset disponible sur le [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

## Avertissement

Projet pédagogique. Ce modèle n'est pas un outil de diagnostic médical.
