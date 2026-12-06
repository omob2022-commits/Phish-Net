"""Tune, evaluate and save the five Phish-Net classifiers."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data_prep import CLASSES
from src.feature_extractor import FEATURE_COLUMNS


SEED = 42


def load_schema(feature_csv: Path) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    data = pd.read_csv(feature_csv, dtype=str, keep_default_na=False)
    if list(data.columns) != ["url", *FEATURE_COLUMNS, "type"]:
        raise ValueError("Expected url, the 18 ordered features, then type.")
    if set(data["type"]) != set(CLASSES):
        raise ValueError(f"Expected labels: {CLASSES}")
    if data["url"].str.strip().eq("").any() or data["url"].duplicated().any():
        raise ValueError("Expected non-empty, unique URLs.")

    features = data.loc[:, list(FEATURE_COLUMNS)].replace("", np.nan).apply(pd.to_numeric)
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError("Feature values must be finite or missing.")
    class_to_id = {label: index for index, label in enumerate(CLASSES)}
    labels = data["type"].map(class_to_id)
    if labels.isna().any():
        raise ValueError("Every target label must map to a class ID.")
    return data, features, labels


def build_pipeline(estimator):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        estimator,
    )


def search_spaces():
    return [
        (
            "Gaussian Naive Bayes",
            "gaussian_naive_bayes",
            GaussianNB(),
            {"gaussiannb__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
        ),
        (
            "Decision Tree",
            "decision_tree",
            DecisionTreeClassifier(random_state=SEED),
            {
                "decisiontreeclassifier__max_depth": [None, 10, 20],
                "decisiontreeclassifier__min_samples_leaf": [1, 4],
            },
        ),
        (
            "Random Forest",
            "random_forest",
            RandomForestClassifier(random_state=SEED, n_jobs=2),
            {
                "randomforestclassifier__n_estimators": [100, 200],
                "randomforestclassifier__min_samples_leaf": [1, 2, 4],
            },
        ),
        (
            "XGBoost",
            "xgboost",
            XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=SEED,
                n_jobs=2,
            ),
            {
                "xgbclassifier__max_depth": [4, 6],
                "xgbclassifier__learning_rate": [0.1, 0.3],
                "xgbclassifier__n_estimators": [100, 200],
            },
        ),
        (
            "Support Vector Machine (SVM)",
            "svm",
            SVC(kernel="rbf", random_state=SEED),
            {"svc__C": [1.0, 3.0, 10.0], "svc__gamma": ["scale", 0.1]},
        ),
    ]


def evaluate(pipeline, X_test, y_test) -> dict:
    predictions = pipeline.predict(X_test)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        predictions,
        average=None,
        labels=list(range(len(CLASSES))),
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    roc_auc = None
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X_test)
        probabilities = np.asarray(probabilities, dtype=float)
        row_sums = probabilities.sum(axis=1, keepdims=True)
        probabilities = np.divide(
            probabilities,
            row_sums,
            out=np.zeros_like(probabilities),
            where=row_sums != 0,
        )
        roc_auc = float(
            roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="macro",
            )
        )
    elif hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(X_test)
        scores = np.asarray(scores, dtype=float)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        roc_auc = float(
            roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="macro",
            )
        )

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(macro_precision),
        "recall_macro": float(macro_recall),
        "f1_macro": float(macro_f1),
        "per_class": {
            CLASSES[index]: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(len(CLASSES))
        },
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=list(range(len(CLASSES))),
        ).tolist(),
        "roc_auc_ovr_macro": roc_auc,
    }


def winner_feature_importance(pipeline) -> dict[str, float]:
    estimator = pipeline.named_steps.get("xgbclassifier")
    if estimator is not None and hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    else:
        estimator = pipeline.steps[-1][1]
        if not hasattr(estimator, "feature_importances_"):
            return {}
        importances = estimator.feature_importances_
    return {
        feature: float(value)
        for feature, value in sorted(
            zip(FEATURE_COLUMNS, importances),
            key=lambda pair: pair[1],
            reverse=True,
        )
    }


def train(feature_csv: Path, artifact_dir: Path) -> dict:
    _, features, labels = load_schema(feature_csv)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=SEED,
    )
    folds = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            X_train,
            y_train,
        )
    )

    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
    }
    searches = {}
    rows = []
    for display_name, slug, estimator, grid in search_spaces():
        search = GridSearchCV(
            build_pipeline(estimator),
            param_grid=grid,
            scoring=scoring,
            cv=folds,
            refit="macro_f1",
            error_score="raise",
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        searches[slug] = search
        index = search.best_index_
        rows.append(
            {
                "model": display_name,
                "slug": slug,
                "candidate_count": len(search.cv_results_["params"]),
                "best_parameters": search.best_params_,
                "cv_accuracy_mean": float(search.cv_results_["mean_test_accuracy"][index]),
                "cv_accuracy_std": float(search.cv_results_["std_test_accuracy"][index]),
                "cv_macro_f1_mean": float(search.cv_results_["mean_test_macro_f1"][index]),
                "cv_macro_f1_std": float(search.cv_results_["std_test_macro_f1"][index]),
            }
        )
        print(
            f"{display_name}: {len(search.cv_results_['params'])} configs, "
            f"Macro-F1 {search.best_score_:.4f}",
            flush=True,
        )

    ranked = sorted(rows, key=lambda row: row["cv_macro_f1_mean"], reverse=True)
    winner_slug = ranked[0]["slug"]
    model_dir = artifact_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        slug = row["slug"]
        pipeline = searches[slug].best_estimator_
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, model_dir / f"{slug}.joblib")
        row["test"] = evaluate(pipeline, X_test, y_test)

    ranked = sorted(rows, key=lambda row: row["cv_macro_f1_mean"], reverse=True)
    winner_slug = ranked[0]["slug"]
    winner = searches[winner_slug].best_estimator_

    results = {
        "seed": SEED,
        "class_order": list(CLASSES),
        "feature_order": list(FEATURE_COLUMNS),
        "split": {"train": len(X_train), "test": len(X_test), "test_fraction": 0.30},
        "cv_folds": 5,
        "selected_model": ranked[0]["model"],
        "models": rows,
        "winner_feature_importance": winner_feature_importance(winner),
    }
    (artifact_dir / "results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(f"Selected model: {ranked[0]['model']}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-csv",
        type=Path,
        default=Path("data/processed/malicious_urls_balanced_20k_features.csv"),
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
    )
    args = parser.parse_args()
    train(args.feature_csv, args.artifacts)


if __name__ == "__main__":
    main()
