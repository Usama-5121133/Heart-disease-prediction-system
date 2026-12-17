"""
ML PIPELINE: load data -> preprocess -> train 3 models -> pick best -> graphs -> save model.
Called automatically by run.py (or run it alone:  python ml/train.py)
"""
import glob
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
ROOT = Path(__file__).resolve().parent.parent


def find_dataset():
    """data/heart_disease_dataset.csv first; otherwise any similar CSV in data/ or the project folder."""
    for folder in [ROOT / "data", ROOT, Path.home() / "Downloads"]:
        hits = sorted(glob.glob(str(folder / "heart_disease_dataset*.csv")))
        if hits:
            return hits[0]
    hits = sorted(glob.glob(str(ROOT / "data" / "*.csv")))
    return hits[0] if hits else None


def train():
    (ROOT / "models").mkdir(exist_ok=True)
    DATA_FILE = find_dataset()
    if DATA_FILE is None:
        raise SystemExit("ERROR: CSV not found. Put heart_disease_dataset.csv inside the 'data' folder.")
    print("Using dataset:", DATA_FILE)
    TARGET = "Heart Disease"
    PLOT_DIR = ROOT / "outputs" / "plots"
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    SEED = 42
    plots = []  # (file name, title)


    def save_plot(name, title):
        plt.tight_layout()
        plt.savefig(PLOT_DIR / name, dpi=110)
        plt.close()
        plots.append({"file": name, "title": title})


    # ---------------------------------------------------------------- 1. Load data
    df = pd.read_csv(DATA_FILE, keep_default_na=False, na_values=["", "NA", "N/A", "NaN", "nan", "null"])  # "None" stays a real value
    df.columns = [c.strip() for c in df.columns]
    print("Shape:", df.shape)
    print(df.head())
    print("\nMissing values:\n", df.isna().sum())

    # Turn the target into 0/1
    y_raw = df[TARGET]
    if not pd.api.types.is_numeric_dtype(y_raw):
        mapping = {"yes": 1, "no": 0, "present": 1, "absent": 0, "presence": 1, "absence": 0,
                   "true": 1, "false": 0, "1": 1, "0": 0}
        y = y_raw.astype(str).str.strip().str.lower().map(mapping)
        if y.isna().any():
            y = pd.Series(pd.factorize(y_raw, sort=True)[0], index=df.index)
    else:
        y = y_raw.astype(int)
    X = df.drop(columns=[TARGET])

    # ------------------------------------------------- 2. Decide numeric / category
    num_cols, cat_cols = [], []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 10:
            num_cols.append(c)
        else:
            cat_cols.append(c)
            X[c] = X[c].fillna("Missing").astype(str)
    print("\nNumeric:", num_cols)
    print("Categorical:", cat_cols)

    # ------------------------------------------------------------- 3. EDA graphs
    tmp = X.copy()
    tmp["_target"] = y.map({0: "No Disease", 1: "Disease"})

    plt.figure(figsize=(5, 4))
    sns.countplot(x="_target", data=tmp, palette=["#4caf50", "#e53935"])
    plt.xlabel(""); plt.title("Target distribution")
    save_plot("01_target_distribution.png", "Target distribution")

    if num_cols:
        n = len(num_cols); cols = 3; rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows))
        for ax, c in zip(np.array(axes).ravel(), num_cols):
            sns.histplot(data=tmp, x=c, hue="_target", kde=True, ax=ax, palette=["#4caf50", "#e53935"])
            ax.set_title(c); ax.legend_.set_title("") if ax.legend_ else None
        for ax in np.array(axes).ravel()[n:]:
            ax.axis("off")
        save_plot("02_numeric_distributions.png", "Numeric features by outcome")

        corr = pd.concat([X[num_cols], y.rename(TARGET)], axis=1).corr()
        plt.figure(figsize=(8, 6.5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title("Correlation heatmap")
        save_plot("03_correlation_heatmap.png", "Correlation heatmap")

    if cat_cols:
        n = len(cat_cols); cols = 3; rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows))
        for ax, c in zip(np.array(axes).ravel(), cat_cols):
            sns.countplot(data=tmp, x=c, hue="_target", ax=ax, palette=["#4caf50", "#e53935"])
            ax.set_title(c); ax.legend_.set_title("") if ax.legend_ else None
        for ax in np.array(axes).ravel()[n:]:
            ax.axis("off")
        save_plot("04_categorical_features.png", "Categorical features by outcome")

    # ------------------------------------------------------ 4. Pipeline + 3 models
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    results, fitted = {}, {}
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)
        results[name] = {
            "cv_auc": round(cv_auc, 4),
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, prob), 4),
        }
        fitted[name] = (pipe, prob, pred)
        print(f"\n{name}: {results[name]}")

    best_name = max(results, key=lambda k: results[k]["cv_auc"])
    best_pipe, best_prob, best_pred = fitted[best_name]
    print(f"\nBEST MODEL: {best_name}")
    print(classification_report(y_test, best_pred, target_names=["No Disease", "Disease"]))

    # --------------------------------------------------------- 5. Result graphs
    res_df = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    res_df.plot(kind="bar", figsize=(9, 4.5), ylim=(0, 1.05))
    plt.xticks(rotation=0); plt.title("Model comparison (test set)")
    plt.legend(loc="lower right")
    save_plot("05_model_comparison.png", "Model comparison")

    plt.figure(figsize=(6.5, 5.5))
    for name, (_, prob, _) in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves"); plt.legend()
    save_plot("06_roc_curves.png", "ROC curves")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, best_pred, display_labels=["No Disease", "Disease"], cmap="Blues", ax=ax)
    ax.set_title(f"Confusion matrix - {best_name}")
    save_plot("07_confusion_matrix.png", "Confusion matrix (best model)")

    perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=10,
                                  random_state=SEED, scoring="roc_auc")
    imp = pd.Series(perm.importances_mean, index=X.columns).sort_values().tail(15)
    plt.figure(figsize=(7, 5))
    imp.plot(kind="barh", color="#1e88e5")
    plt.title("Feature importance (permutation, ROC-AUC drop)")
    save_plot("08_feature_importance.png", "Feature importance")

    # ----------------------------------------------------------------- 6. Save
    best_pipe.fit(X, y)  # final model trained on all data
    joblib.dump(best_pipe, ROOT / "models" / "model.pkl")

    features = []
    for c in X.columns:
        if c in num_cols:
            features.append({"name": c, "type": "number", "min": float(df[c].min()),
                             "max": float(df[c].max()), "default": round(float(df[c].median()), 2)})
        else:
            features.append({"name": c, "type": "category",
                             "choices": sorted(str(v) for v in X[c].unique())})

    meta = {"target": TARGET, "best_model": best_name, "metrics": results,
            "features": features, "plots": plots, "n_rows": int(len(df))}
    with open(ROOT / "models" / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDone. Saved models/model.pkl, models/meta.json and graphs in outputs/plots/")
    return meta


if __name__ == "__main__":
    train()
