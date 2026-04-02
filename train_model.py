"""
EcoType — Forest Cover Type: full training pipeline (EDA, preprocessing, models, tuning).
Saves preprocessor, feature selector, best model, and metrics for Streamlit inference.
"""

from __future__ import annotations

import os
import ssl
import warnings

import certifi

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler
from sklearn.base import clone
from sklearn.datasets import fetch_covtype
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preprocessing import ForestCoverPreprocessor
from utils import COVER_TYPE_NAMES, NUMERIC_FEATURE_NAMES

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
SAMPLE_SIZE = 145891
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
EDA_DIR = os.path.join(ARTIFACTS_DIR, "eda_plots")


def load_sampled_data():
    # Help fetch_covtype on corporate/strict SSL environments
    try:
        if os.environ.get("ECOTYPE_SSL_UNVERIFIED") == "1":
            ssl._create_default_https_context = ssl._create_unverified_context  # noqa: S506
        else:

            def _https_ctx():
                return ssl.create_default_context(cafile=certifi.where())

            ssl._create_default_https_context = _https_ctx
    except Exception:
        pass
    data = fetch_covtype()
    X = data.data
    y = data.target
    X_s, _, y_s, _ = train_test_split(
        X, y, train_size=SAMPLE_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return X_s, y_s


def run_eda(X: np.ndarray, y: np.ndarray) -> None:
    os.makedirs(EDA_DIR, exist_ok=True)
    df = pd.DataFrame(X[:, :10], columns=NUMERIC_FEATURE_NAMES)
    df["Cover_Type"] = y

    plt.figure(figsize=(9, 4))
    vc = pd.Series(y).value_counts().sort_index()
    sns.barplot(
        x=vc.index.astype(str),
        y=vc.values,
        hue=vc.index.astype(str),
        palette="viridis",
        legend=False,
    )
    plt.xlabel("Cover_Type")
    plt.ylabel("Count")
    plt.title("Class distribution (target)")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "class_distribution.png"), dpi=120)
    plt.close()

    plt.figure(figsize=(10, 8))
    sns.heatmap(df[NUMERIC_FEATURE_NAMES].corr(), annot=False, cmap="coolwarm", center=0)
    plt.title("Numeric feature correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "correlation_heatmap.png"), dpi=120)
    plt.close()

    summary_path = os.path.join(ARTIFACTS_DIR, "eda_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Shape: {X.shape}\n")
        f.write(f"Duplicates: {pd.DataFrame(X).duplicated().sum()}\n")
        f.write(f"Missing values: {np.isnan(X).sum()}\n\n")
        f.write("Class counts:\n")
        f.write(pd.Series(y).value_counts().sort_index().to_string())
        f.write("\n\nDescribe (numeric):\n")
        f.write(df[NUMERIC_FEATURE_NAMES].describe().to_string())
    print(f"EDA summary written to {summary_path}")


def plot_confusion(cm: np.ndarray, labels: list[str], path: str) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_feature_importance(importances: np.ndarray, names: list[str], path: str, top: int = 20) -> None:
    order = np.argsort(importances)[::-1][:top]
    plt.figure(figsize=(8, 6))
    y_labels = [names[i] for i in order]
    sns.barplot(x=importances[order], y=y_labels, hue=y_labels, palette="crest", legend=False)
    plt.xlabel("Importance")
    plt.title(f"Top {top} feature importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def build_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=25),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),
            ]
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=10,
            learning_rate=0.1,
            objective="multi:softprob",
            num_class=7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    print("Loading data...")
    X, y = load_sampled_data()
    print(f"Sample shape: {X.shape}, target: {np.unique(y)}")

    run_eda(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print("Fitting preprocessor...")
    prep = ForestCoverPreprocessor()
    X_train_p = prep.fit_transform(X_train)
    X_test_p = prep.transform(X_test)

    print("Random oversampling (training set)...")
    ros = RandomOverSampler(random_state=RANDOM_STATE)
    X_tr, y_tr = ros.fit_resample(X_train_p, y_train)

    print("Feature selection (SelectFromModel / Random Forest median threshold)...")
    rf_sel = RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1)
    selector = SelectFromModel(rf_sel, threshold="median")
    X_tr_s = selector.fit_transform(X_tr, y_tr)
    X_test_s = selector.transform(X_test_p)
    selected_count = X_tr_s.shape[1]
    print(f"Selected features: {selected_count} / {X.shape[1]}")

    feature_names_full = NUMERIC_FEATURE_NAMES + [f"Wilderness_{i}" for i in range(1, 5)] + [f"Soil_{i}" for i in range(1, 41)]
    mask = selector.get_support()
    selected_names = [feature_names_full[i] for i, m in enumerate(mask) if m]

    le = LabelEncoder()
    y_tr_xgb = le.fit_transform(y_tr)
    y_test_xgb = le.transform(y_test)

    models = build_models()
    results = {}
    label_names = [COVER_TYPE_NAMES[i] for i in sorted(COVER_TYPE_NAMES.keys())]

    for name, clf in models.items():
        print(f"\nTraining: {name}...")
        if name == "XGBoost":
            clf.fit(X_tr_s, y_tr_xgb)
            y_pred = clf.predict(X_test_s)
            y_pred = le.inverse_transform(y_pred.astype(int))
        else:
            clf.fit(X_tr_s, y_tr)
            y_pred = clf.predict(X_test_s)

        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        print(f"Accuracy: {acc:.4f}")
        report = classification_report(y_test, y_pred, labels=list(range(1, 8)), target_names=label_names, zero_division=0)
        print(report)

        cm = confusion_matrix(y_test, y_pred, labels=list(range(1, 8)))
        plot_confusion(cm, label_names, os.path.join(ARTIFACTS_DIR, f"cm_{name.replace(' ', '_')}.png"))

    best_name = max(results, key=results.get)
    print(f"\nBest model (accuracy): {best_name} -> {results[best_name]:.4f}")

    best_clf = models[best_name]
    if best_name == "XGBoost":
        best_clf.fit(X_tr_s, y_tr_xgb)
    else:
        best_clf.fit(X_tr_s, y_tr)

    # Feature importance plot from a fresh RF on selected features
    rf_vis = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf_vis.fit(X_tr_s, y_tr)
    imp = rf_vis.feature_importances_
    plot_feature_importance(imp, selected_names, os.path.join(EDA_DIR, "feature_importance_rf.png"))

    print(f"\nHyperparameter tuning ({best_name})...")
    if best_name == "Random Forest":
        param_dist = {
            "n_estimators": [200, 400],
            "max_depth": [20, 30, None],
            "min_samples_leaf": [1, 2, 4],
        }
        base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
        search = RandomizedSearchCV(
            base,
            param_distributions=param_dist,
            n_iter=12,
            cv=3,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_tr_s, y_tr)
        best_clf = search.best_estimator_
        print("Best params:", search.best_params_)
    elif best_name == "XGBoost":
        param_dist = {
            "n_estimators": [200, 400],
            "max_depth": [6, 10, 14],
            "learning_rate": [0.05, 0.1, 0.15],
            "subsample": [0.8, 1.0],
        }
        base = XGBClassifier(
            objective="multi:softprob",
            num_class=7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )
        search = RandomizedSearchCV(
            base,
            param_distributions=param_dist,
            n_iter=12,
            cv=3,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_tr_s, y_tr_xgb)
        best_clf = search.best_estimator_
        print("Best params:", search.best_params_)
    elif best_name == "Decision Tree":
        param_dist = {"max_depth": [15, 25, 35, None], "min_samples_leaf": [1, 2, 4, 8]}
        base = DecisionTreeClassifier(random_state=RANDOM_STATE)
        search = RandomizedSearchCV(
            base,
            param_distributions=param_dist,
            n_iter=12,
            cv=3,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_tr_s, y_tr)
        best_clf = search.best_estimator_
        print("Best params:", search.best_params_)
    elif best_name == "Logistic Regression":
        param_dist = {"clf__C": [0.1, 1.0, 10.0], "clf__solver": ["lbfgs", "saga"]}
        search = RandomizedSearchCV(
            clone(models["Logistic Regression"]),
            param_distributions=param_dist,
            n_iter=6,
            cv=3,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_tr_s, y_tr)
        best_clf = search.best_estimator_
        print("Best params:", search.best_params_)
    elif best_name == "KNN":
        param_dist = {"clf__n_neighbors": [3, 5, 7, 11, 15]}
        search = RandomizedSearchCV(
            clone(models["KNN"]),
            param_distributions=param_dist,
            n_iter=5,
            cv=3,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_tr_s, y_tr)
        best_clf = search.best_estimator_
        print("Best params:", search.best_params_)

    if best_name == "XGBoost":
        y_final = best_clf.predict(X_test_s)
        y_final = le.inverse_transform(y_final.astype(int))
    else:
        y_final = best_clf.predict(X_test_s)

    final_acc = accuracy_score(y_test, y_final)
    print(f"\nTuned test accuracy: {final_acc:.4f}")
    plot_confusion(
        confusion_matrix(y_test, y_final, labels=list(range(1, 8))),
        label_names,
        os.path.join(ARTIFACTS_DIR, "cm_best_tuned.png"),
    )

    bundle = {
        "model": best_clf,
        "preprocessor": prep,
        "selector": selector,
        "label_encoder": le,
        "best_model_name": best_name,
        "feature_names_selected": selected_names,
        "results_all_models": results,
        "final_accuracy": float(final_acc),
    }

    model_path = os.path.join(ARTIFACTS_DIR, "forest_cover_model.pkl")
    joblib.dump(bundle, model_path)
    print(f"\nSaved bundle to {model_path}")


if __name__ == "__main__":
    main()
