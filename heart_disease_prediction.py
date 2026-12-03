"""CardioSense AI: educational heart-disease classification pipeline.

This project is for learning only. It is not a medical diagnostic tool.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
    classification_report, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_CANDIDATES = ("num", "target")


def load_data(csv_path: str | None = None) -> pd.DataFrame:
    """Load a CSV locally, or request an upload when running in Colab."""
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return pd.read_csv(path)
    try:
        from google.colab import files
    except ImportError as exc:
        raise ValueError(
            "Pass a CSV path, e.g. python heart_disease_prediction.py --data heart.csv"
        ) from exc
    uploaded = files.upload()
    if not uploaded:
        raise ValueError("No CSV file was uploaded.")
    filename = next(iter(uploaded))
    return pd.read_csv(filename)


def prepare_features(
    data: pd.DataFrame, target_column: str | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Validate data and convert the target to a binary label.

    The UCI-style num target maps 0 to no disease label and values >0 to
    disease label. A target column must already contain only 0 and 1.
    """
    df = data.copy()
    if target_column is None:
        target_column = next(
            (name for name in TARGET_CANDIDATES if name in df.columns), None
        )
    if target_column is None or target_column not in df.columns:
        raise ValueError(
            "Target column not found. Expected num or target, or pass --target-column."
        )

    df = df.dropna(subset=[target_column])
    raw_target = df[target_column]

    if target_column == "num":
        numeric_target = pd.to_numeric(raw_target, errors="coerce")
        valid = numeric_target.notna()
        df = df.loc[valid].copy()
        y = (numeric_target.loc[valid] > 0).astype(int)
    else:
        values = set(pd.Series(raw_target).dropna().unique())
        if not values.issubset({0, 1, False, True}):
            raise ValueError(
                f"{target_column} must be binary (0/1). "
                "For the original 0-4 target, use the num column."
            )
        y = raw_target.astype(int)

    X = df.drop(columns=[target_column, "id", "dataset"], errors="ignore")
    if X.empty:
        raise ValueError("No feature columns remain after removing the target.")
    if y.nunique() != 2:
        raise ValueError("The dataset must contain both target classes (0 and 1).")
    return X, y


def build_model(X: pd.DataFrame) -> Pipeline:
    """Keep preprocessing inside the pipeline to prevent data leakage."""
    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers)
    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(
        [("preprocessing", preprocessor), ("classifier", classifier)]
    )


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> dict[str, float]:
    """Evaluate once on the held-out test set and save results."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    print("\n=== Random Forest: held-out test set ===")
    for name, score in metrics.items():
        print(f"{name.replace('_', ' ').title():12s}: {score:.3f}")

    report = classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["No disease label", "Disease label"],
        output_dict=True, zero_division=0,
    )
    print(
        classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["No disease label", "Disease label"],
            zero_division=0,
        )
    )
    pd.DataFrame(report).transpose().to_csv(
        output_dir / "classification_report.csv"
    )
    pd.DataFrame(
        [{"metric": name, "score": score} for name, score in metrics.items()]
    ).to_csv(output_dir / "evaluation_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1],
        display_labels=["No disease", "Disease"],
        cmap="Blues", values_format="d", ax=ax,
    )
    ax.set_title("CardioSense AI | Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, probabilities, ax=ax)
    ax.set_title("CardioSense AI | ROC Curve")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=200)
    plt.close(fig)

    feature_names = model.named_steps["preprocessing"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_
    importance = pd.Series(importances, index=feature_names).sort_values(
        ascending=False
    )
    importance.head(15).sort_values().plot(
        kind="barh", figsize=(9, 6), title="Top 15 Feature Importances"
    )
    plt.xlabel("Random Forest importance")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=200)
    plt.close()

    return metrics


def run_experiment(
    data: pd.DataFrame,
    output_dir: str = "artifacts",
    target_column: str | None = None,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    X, y = prepare_features(data, target_column)
    print("Dataset shape:", data.shape)
    print("\nTarget distribution:")
    print(y.value_counts().sort_index().rename(index={0: "No disease", 1: "Disease"}))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    model = build_model(X_train)

    # Cross-validation uses training data only. The test set remains untouched.
    minority_count = int(y_train.value_counts().min())
    if minority_count >= 2:
        folds = min(5, minority_count)
        cv = StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=RANDOM_STATE
        )
        scores = cross_validate(
            model, X_train, y_train, cv=cv,
            scoring=[
                "accuracy", "balanced_accuracy", "precision",
                "recall", "f1", "roc_auc",
            ],
            n_jobs=-1,
        )
        print(f"\n=== {folds}-fold cross-validation (training data only) ===")
        for metric in (
            "accuracy", "balanced_accuracy", "precision",
            "recall", "f1", "roc_auc",
        ):
            values = scores[f"test_{metric}"]
            print(f"{metric:20s}: {values.mean():.3f} +/- {values.std():.3f}")
    else:
        print("\nCross-validation skipped: too few minority-class samples.")

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    print(
        "\nBaseline accuracy:",
        f"{accuracy_score(y_test, baseline.predict(X_test)):.3f}",
    )

    # Compare two models on the same held-out test split.
    model.fit(X_train, y_train)
    logistic_model = Pipeline(
        [
            ("preprocessing", model.named_steps["preprocessing"]),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    logistic_model.fit(X_train, y_train)

    rf_predictions = model.predict(X_test)
    rf_probabilities = model.predict_proba(X_test)[:, 1]
    log_predictions = logistic_model.predict(X_test)
    log_probabilities = logistic_model.predict_proba(X_test)[:, 1]

    comparison = pd.DataFrame(
        [
            {
                "model": "Random Forest",
                "accuracy": accuracy_score(y_test, rf_predictions),
                "precision": precision_score(y_test, rf_predictions, zero_division=0),
                "recall": recall_score(y_test, rf_predictions, zero_division=0),
                "f1": f1_score(y_test, rf_predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, rf_probabilities),
            },
            {
                "model": "Logistic Regression",
                "accuracy": accuracy_score(y_test, log_predictions),
                "precision": precision_score(y_test, log_predictions, zero_division=0),
                "recall": recall_score(y_test, log_predictions, zero_division=0),
                "f1": f1_score(y_test, log_predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, log_probabilities),
            },
        ]
    )
    comparison.to_csv(output_path / "model_comparison.csv", index=False)
    print("\n=== Model comparison: held-out test set ===")
    print(comparison.to_string(index=False))

    metrics = evaluate_model(model, X_test, y_test, output_path)
    joblib.dump(model, output_path / "cardiosense_random_forest.joblib")

    print("\nSaved model and evaluation artifacts to:", output_path.resolve())
    print("Final test metrics:", metrics)
    print(
        "\nEducational demonstration only. Predictions are not diagnoses "
        "or clinically validated risk estimates."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the CardioSense AI educational model."
    )
    parser.add_argument(
        "--data",
        help="Input CSV path. If omitted in Google Colab, upload a CSV.",
    )
    parser.add_argument(
        "--target-column",
        default=None,
        help="Target column name. Defaults to num or target.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory for plots, metrics, and the saved model.",
    )
    args = parser.parse_args()
    dataset = load_data(args.data)
    run_experiment(dataset, args.output_dir, args.target_column)


if __name__ == "__main__":
    main()
