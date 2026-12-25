"""Airflow task 6: find the best MLflow run, test it, and register it."""
import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.config import (
    DATA_DIR, EXPERIMENT, MODEL_ALIAS, MODEL_NAME, NUMERIC, PRIMARY_METRIC,
    TRACKING_URI,
)
from src.train import evaluate


def select_best() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    # Query MLflow programmatically for all finished runs, sorted by
    # validation RMSE from lowest (best) to highest.
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{PRIMARY_METRIC} ASC"],
    )
    if runs.empty:
        raise RuntimeError("No finished runs found. Train some models first.")

    # Print a comparison table of every run.
    columns = ["tags.mlflow.runName", "params.n_estimators", "params.max_depth",
               "params.learning_rate", "metrics.val_rmse", "metrics.val_mae",
               "metrics.val_r2"]
    table = runs[columns].rename(columns=lambda c: c.split(".")[-1])
    print(table.round(4).to_string(index=False))

    # The first row has the lowest RMSE, so it is the best model.
    best = runs.iloc[0]
    run_id = best["run_id"]

    # Score the winner on the test set. The test set is only used here, after
    # the choice is made, so this is a fair estimate on data it has never seen.
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)
    test = pd.read_csv(DATA_DIR / "test.csv", dtype={c: float for c in NUMERIC})
    test_metrics = evaluate(model, test, "test")
    for name, value in test_metrics.items():
        client.log_metric(run_id, name, value)

    # Promote it in the MLflow Model Registry: register a new version and
    # point the "champion" alias at it. The API always loads @champion.
    version = mlflow.register_model(model_uri, MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)

    # Tag runs so the best one is easy to spot in the MLflow UI.
    for other_id in runs["run_id"]:
        client.set_tag(other_id, "best_model", str(other_id == run_id).lower())

    print(f"\nBest run: {best['tags.mlflow.runName']} ({run_id})")
    print("Test metrics:", {k: round(v, 4) for k, v in test_metrics.items()})
    print(f"Registered {MODEL_NAME} version {version} as @{MODEL_ALIAS}")


if __name__ == "__main__":
    select_best()
