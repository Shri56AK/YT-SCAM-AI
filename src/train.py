import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (DEFAULT_DATA_PATH, MODEL_DIR, MODEL_PATH, REPORT_DIR,
                        METRICS_PATH, CV_RESULTS_PATH, CONFUSION_MATRIX_PATH)
from src.data import load_dataset, combine_text

def build_searches(cv):
    """Small, reproducible hyperparameter searches; preprocessing stays inside each fold."""
    common = {
        "tfidf__max_features": [5000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
    }
    candidates = [
        ("LinearSVC", LinearSVC(class_weight="balanced", random_state=42),
         {**common, "classifier__C": [0.5, 1.0, 2.0]}),
        ("LogisticRegression", LogisticRegression(class_weight="balanced", max_iter=4000, random_state=42),
         {**common, "classifier__C": [0.5, 1.0, 2.0]}),
        ("RandomForest", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
         {"tfidf__max_features": [5000], "tfidf__ngram_range": [(1, 2)],
          "classifier__n_estimators": [200, 400], "classifier__max_depth": [None, 40]}),
        ("ExtraTrees", ExtraTreesClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
         {"tfidf__max_features": [5000], "tfidf__ngram_range": [(1, 2)],
          "classifier__n_estimators": [200, 400], "classifier__max_depth": [None, 40]}),
    ]
    searches = []
    for name, classifier, params in candidates:
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(strip_accents="unicode", sublinear_tf=True)),
            ("classifier", classifier),
        ])
        searches.append((name, GridSearchCV(
            pipeline, params, scoring="f1", cv=cv, n_jobs=-1,
            refit=True, verbose=0, return_train_score=False
        )))
    return searches

def train(data_path=DEFAULT_DATA_PATH, model_path=MODEL_PATH, test_size=0.2, folds=5):
    df = load_dataset(data_path)
    X = combine_text(df)
    y = df["CLASS"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    n_splits = min(folds, int(y_train.value_counts().min()))
    if n_splits < 2:
        raise ValueError("Not enough examples per class for stratified cross-validation.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    results, fitted_searches = [], []
    best_name, best_search, best_cv_f1 = None, None, -1
    for name, search in build_searches(cv):
        print(f"\nTuning {name}...")
        search.fit(X_train, y_train)
        row = {
            "model": name,
            "best_cv_f1": float(search.best_score_),
            "best_params": json.dumps(search.best_params_, default=str),
        }
        results.append(row)
        fitted_searches.append((name, search))
        print(f"{name}: CV F1={search.best_score_:.4f}; params={search.best_params_}")
        if search.best_score_ > best_cv_f1:
            best_name, best_search, best_cv_f1 = name, search, search.best_score_

    # Calibrate the selected model using training folds only; never use the final test set here.
    try:
        calibrated = CalibratedClassifierCV(estimator=best_search.best_estimator_,
                                            method="sigmoid", cv=cv)
    except TypeError:  # compatibility with older supported scikit-learn releases
        calibrated = CalibratedClassifierCV(base_estimator=best_search.best_estimator_,
                                            method="sigmoid", cv=cv)
    calibrated.fit(X_train, y_train)
    predictions = calibrated.predict(X_test)
    probabilities = calibrated.predict_proba(X_test)[:, 1]

    metrics = {
        "selected_model": best_name,
        "selection_metric": "mean_stratified_cv_f1",
        "best_cross_validation_f1": float(best_cv_f1),
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
        },
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "dataset_rows_after_cleaning": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds": int(n_splits),
        "label_mapping": {"0": "not_spam", "1": "spam"},
        "probability_note": "Calibrated model scores; not a guarantee that a comment or URL is safe.",
        "best_params": best_search.best_params_,
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated, model_path)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(results).sort_values("best_cv_f1", ascending=False).to_csv(CV_RESULTS_PATH, index=False)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["Not spam", "Spam"], cmap="Blues"
    )
    disp.ax_.set_title(f"Confusion Matrix — {best_name}")
    disp.figure_.tight_layout()
    disp.figure_.savefig(CONFUSION_MATRIX_PATH, dpi=160)
    plt.close(disp.figure_)

    print("\nFinal held-out test metrics:")
    print(json.dumps(metrics["test_metrics"], indent=2))
    print(f"\nSelected: {best_name}")
    print(f"Saved model: {model_path}")
    print(f"Saved report: {METRICS_PATH}")
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune and train the YT-SCAM AI classifier.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to labelled CSV")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Output model path")
    parser.add_argument("--folds", type=int, default=5, help="Stratified CV folds")
    args = parser.parse_args()
    train(args.data, args.model, folds=args.folds)
