"""Load trusted project artifacts and run the same ordered URL feature schema."""

import json
from pathlib import Path

import joblib
import pandas as pd

from src.feature_extractor import FEATURE_COLUMNS, extract_features


TRUSTED_MODEL_FILES = {
    "Gaussian Naive Bayes": "gaussian_naive_bayes.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
    "Support Vector Machine (SVM)": "svm.joblib",
}


def load_results(root: Path) -> dict:
    results_path = root / "artifacts" / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if results.get("feature_order") != list(FEATURE_COLUMNS):
        raise ValueError("Saved feature order does not match the shared extractor.")
    if set(results["class_order"]) != {"benign", "defacement", "phishing", "malware"}:
        raise ValueError("Unexpected saved class order.")
    return results


def load_model(root: Path, model_name: str):
    if model_name not in TRUSTED_MODEL_FILES:
        raise ValueError("Only trusted project models may be loaded.")
    path = root / "artifacts" / "models" / TRUSTED_MODEL_FILES[model_name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved model: {path}")
    return joblib.load(path)


def predict_url(root: Path, model_name: str, url: str) -> tuple[str, dict[str, float]]:
    features = extract_features(url)
    frame = pd.DataFrame([[features[column] for column in FEATURE_COLUMNS]],
                         columns=list(FEATURE_COLUMNS))
    pipeline = load_model(root, model_name)
    results = load_results(root)
    predicted_id = int(pipeline.predict(frame)[0])
    probabilities = {}
    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(frame)[0]
        probabilities = {
            results["class_order"][index]: float(score)
            for index, score in enumerate(scores)
        }
    else:
        predicted_label = results["class_order"][predicted_id]
        probabilities = {predicted_label: 1.0}
    return results["class_order"][predicted_id], probabilities


def predict_manual(root: Path, model_name: str, values: dict) -> tuple[str, dict[str, float]]:
    frame = pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]],
                         columns=list(FEATURE_COLUMNS))
    pipeline = load_model(root, model_name)
    results = load_results(root)
    predicted_id = int(pipeline.predict(frame)[0])
    probabilities = {}
    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(frame)[0]
        probabilities = {
            results["class_order"][index]: float(score)
            for index, score in enumerate(scores)
        }
    else:
        probabilities = {results["class_order"][predicted_id]: 1.0}
    return results["class_order"][predicted_id], probabilities
