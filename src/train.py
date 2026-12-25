"""Airflow tasks 2-5: train one hyperparameter combination and log it to MLflow.

Airflow runs this file four times, once per combination:
    python -m src.train --index 0   (then 1, 2, 3)
"""
import argparse

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    CATEGORICAL, DATA_DIR, EXPERIMENT, FEATURES, NUMERIC, SEARCH_SPACE, SEED,
    TARGET, TRACKING_URI,
)


def build_model(params: dict) -> Pipeline:
    """Build the data cleaning steps and the model as one object.

    Saving them together means the API cleans new data exactly the same way
    the training data was cleaned.
    """
    preprocess = ColumnTransformer([
        # total_bedrooms has some blanks; fill them with the column's median.
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        # Turn the text column into 0/1 columns the model can use.
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    # Gradient boosting: builds many small decision trees, each one fixing
    # the errors of the trees before it.
    model = GradientBoostingRegressor(**params, random_state=SEED)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(model, df: pd.DataFrame, prefix: str) -> dict:
    """Score the model on one dataset.

    RMSE = typical error in dollars, punishing big misses more (lower is better)
    MAE  = average error in dollars (lower is better)
    R2   = share of the price differences the model explains (1.0 is perfect)
    """
    predicted = model.predict(df[FEATURES])
    return {
        f"{prefix}_rmse": root_mean_squared_error(df[TARGET], predicted),
        f"{prefix}_mae": mean_absolute_error(df[TARGET], predicted),
        f"{prefix}_r2": r2_score(df[TARGET], predicted),
    }


def train_one(index: int) -> None:
    params = SEARCH_SPACE[index]  # pick this task's combination

    # Read numbers as decimals so the saved model accepts 27 as well as 27.0.
    types = {column: float for column in NUMERIC}
    train = pd.read_csv(DATA_DIR / "train.csv", dtype=types)
    val = pd.read_csv(DATA_DIR / "val.csv", dtype=types)

    # Connect to the MLflow server and choose our experiment.
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # Everything inside this block is recorded as ONE MLflow run.
    run_name = "gbr_n{n_estimators}_d{max_depth}_lr{learning_rate}".format(**params)
    with mlflow.start_run(run_name=run_name):
        # 1. Log the hyperparameters.
        mlflow.log_params({"model_type": "GradientBoostingRegressor", **params})

        # 2. Train the model on the training set.
        model = build_model(params)
        model.fit(train[FEATURES], train[TARGET])

        # 3. Log the evaluation metrics for the training and validation sets.
        metrics = {**evaluate(model, train, "train"), **evaluate(model, val, "val")}
        mlflow.log_metrics(metrics)

        # 4. Log the trained model itself as an artifact. The signature records
        #    which input columns the model expects.
        example = train[FEATURES].head(3)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict(example)),
            serialization_format="cloudpickle",
        )
        print(run_name, {k: round(v, 4) for k, v in metrics.items()})


# Read the --index number that Airflow passes in, then train that combination.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True,
                        choices=range(len(SEARCH_SPACE)))
    train_one(parser.parse_args().index)
