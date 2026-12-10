"""Entraînement et sauvegarde du modèle retenu dans le notebook.

Reproduit la chaîne finale de notebooks/pfafinal.ipynb :
- découpage train / test 80/20 stratifié (seed 42) ;
- 5 variables retenues par le LASSO ;
- pipeline StandardScaler -> régression logistique (C=1, class_weight='balanced'),
  hyperparamètres choisis par GridSearchCV sur le rappel Maligne ;
- seuil de décision choisi en validation croisée sur le train
  (meilleure précision parmi les seuils qui donnent un rappel Maligne >= 0.98).

Usage :
    python modele.py          # réentraîne et écrit models/modele_cancer.joblib
"""
from __future__ import annotations

import datetime as dt
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TEST_SIZE = 0.20
RAPPEL_CIBLE = 0.98
VARIABLES = ["mean concave points", "worst radius", "worst texture",
             "worst concave points", "worst symmetry"]
CHEMIN_MODELE = Path(__file__).resolve().parent / "models" / "modele_cancer.joblib"
VERSION_FORMAT = 1

# scikit-learn 1.10 annonce le remplacement de C par alpha ; C reste valable de 1.6 à 1.13.
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


def entrainer() -> dict:
    """Entraîne le modèle et renvoie tout ce dont le dashboard a besoin."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)  # 0 = Malin, 1 = Bénin

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    X_train, X_test = X_train[VARIABLES], X_test[VARIABLES]

    modele = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, class_weight="balanced", max_iter=5000, random_state=SEED))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Probabilités hors-fold sur le train : P(Malin) = colonne 0
    oof_mal = cross_val_predict(modele, X_train, y_train, cv=cv, method="predict_proba")[:, 0]
    y_train_mal = (y_train.to_numpy() == 0).astype(int)
    prec, rec, thr = precision_recall_curve(y_train_mal, oof_mal)
    prec, rec = prec[:-1], rec[:-1]
    ok = rec >= RAPPEL_CIBLE
    seuil = float(thr[np.where(ok)[0][np.argmax(prec[ok])]])

    modele.fit(X_train, y_train)
    test_mal = modele.predict_proba(X_test)[:, 0]

    return {
        "version_format": VERSION_FORMAT,
        "modele": modele,
        "variables": VARIABLES,
        "seuil": seuil,
        "rappel_cible": RAPPEL_CIBLE,
        "X_train": X_train.reset_index(drop=True),
        "y_train_malin": y_train_mal,
        "proba_train_cv": oof_mal,
        "X_test": X_test.reset_index(drop=True),
        "y_test_malin": (y_test.to_numpy() == 0).astype(int),
        "proba_test": test_mal,
        "infos": {
            "entraine_le": dt.datetime.now().isoformat(timespec="seconds"),
            "scikit_learn": sklearn.__version__,
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
    }


def sauvegarder(paquet: dict, chemin: Path = CHEMIN_MODELE) -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquet, chemin, compress=3)
    return chemin


def charger(chemin: Path = CHEMIN_MODELE) -> dict:
    """Charge le modèle sauvegardé ; le réentraîne s'il manque ou s'il est illisible."""
    try:
        paquet = joblib.load(chemin)
        if paquet.get("version_format") == VERSION_FORMAT:
            return paquet
    except Exception:  # fichier absent, ou créé avec une version incompatible
        pass
    paquet = entrainer()
    try:
        sauvegarder(paquet, chemin)
    except OSError:
        pass  # dossier en lecture seule (ex. hébergement) : on garde le modèle en mémoire
    return paquet


if __name__ == "__main__":
    p = entrainer()
    chemin = sauvegarder(p)
    fn = int(((p["proba_test"] < p["seuil"]) & (p["y_test_malin"] == 1)).sum())
    fp = int(((p["proba_test"] >= p["seuil"]) & (p["y_test_malin"] == 0)).sum())
    print(f"Modèle sauvegardé : {chemin}")
    print(f"Seuil retenu : P(Malin) >= {p['seuil']:.3f}")
    print(f"Test : {fn} cancer(s) manqué(s), {fp} fausse(s) alerte(s)")
