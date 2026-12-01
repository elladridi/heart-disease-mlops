"""Modular ML pipeline for heart disease prediction."""

import logging
from contextlib import contextmanager

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("heart-disease")

TARGET = "HeartDisease"
ZERO_MEANS_MISSING = ["Cholesterol", "RestingBP"]


@contextmanager
def mlflow_run(run_name):
    """Use the current MLflow run, or start one if needed."""
    active_run = mlflow.active_run()
    if active_run is not None:
        yield active_run
    else:
        with mlflow.start_run(run_name=run_name) as run:
            yield run


def prepare_data(path, test_size=0.2, random_state=42):
    """Load the CSV, clean it and split it into train/test sets.

    Args:
        path (str): Path to heart.csv.
        test_size (float): Fraction of data used for testing.
        random_state (int): Seed for a reproducible split.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    if mlflow.active_run() is not None:
        mlflow.log_params({"test_size": test_size, "data_random_state": random_state})

    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Column '{TARGET}' not found in {path}")

    n_before = len(df)
    df = df.drop_duplicates()
    logger.info(
        "Loaded %s: %d rows (%d after dropping duplicates)",
        path,
        n_before,
        len(df),
    )

    for col in ZERO_MEANS_MISSING:
        if col in df.columns:
            n_zero = int((df[col] == 0).sum())
            df[col] = df[col].replace(0, float("nan"))
            logger.info("%s: %d zeros converted to missing", col, n_zero)

    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def train_model(X_train, y_train, n_estimators=200, random_state=42):
    """Build and train a preprocessing + Random Forest pipeline."""
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    num_cols = X_train.select_dtypes(include="number").columns.tolist()

    preprocessing = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
        ]
    )

    model = Pipeline(
        [
            ("prep", preprocessing),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    random_state=random_state,
                ),
            ),
        ]
    )

    with mlflow_run("train"):
        logger.info("Training on %d rows (%d trees)", len(X_train), n_estimators)
        model.fit(X_train, y_train)
        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "model_random_state": random_state,
            }
        )
        mlflow.sklearn.log_model(
            model,
            name="heart-disease-model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model and log its metrics to MLflow."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    with mlflow_run("evaluation"):
        mlflow.log_metrics(
            {
                name: float(value)
                for name, value in metrics.items()
                if name != "confusion_matrix"
            }
        )

    return metrics


def save_model(model, path="model.joblib"):
    """Save the trained model to disk with joblib."""
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)


def load_model(path="model.joblib"):
    """Load a saved model from disk."""
    logger.info("Loading model from %s", path)
    return joblib.load(path)


def predict(model, features):
    """Predict heart-disease class and probability for one patient."""
    row = pd.DataFrame([features])
    prediction = int(model.predict(row)[0])

    positive_class_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(row)[0][positive_class_index])

    return {
        "prediction": prediction,
        "heart_disease_probability": probability,
    }
