"""Airflow DAG: prepare data -> train 4 models -> select the best model.

A DAG (Directed Acyclic Graph) lists the tasks and the order they run in.
Airflow runs each task, retries or reports failures, and shows progress in
its web page.
"""
import os
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

# Where the project lives, and which Python runs the ML code.
# Airflow and the ML code are installed in separate environments so their
# packages cannot conflict; each task calls the ML environment's Python.
PROJECT_DIR = os.getenv("PROJECT_DIR", str(Path(__file__).resolve().parents[1]))
ML_PYTHON = os.getenv("ML_PYTHON", f"{PROJECT_DIR}/.venv-ml/bin/python")
N_COMBINATIONS = 4  # must match len(SEARCH_SPACE) in src/config.py


def step(task_id: str, module: str) -> BashOperator:
    """Create a task that runs one of our Python scripts."""
    return BashOperator(
        task_id=task_id,
        bash_command=f'"{ML_PYTHON}" -m {module}',
        cwd=PROJECT_DIR,
    )


with DAG(
    dag_id="house_price_pipeline",
    description="Tune, track and register a house price model",
    start_date=datetime(2025, 1, 1),
    schedule=None,        # only runs when we trigger it
    catchup=False,        # do not run for past dates
    max_active_tasks=2,   # train at most 2 models at a time
    tags=["mlflow", "house-prices"],
) as dag:
    # Task 1: prepare the data.
    prepare = step("prepare_data", "src.data")

    # Tasks 2-5: one training task per hyperparameter combination.
    training = [
        step(f"train_model_{i + 1}", f"src.train --index {i}")
        for i in range(N_COMBINATIONS)
    ]

    # Task 6: pick and register the best model.
    select = step("select_best_model", "src.select_best")

    # Order: prepare first, then all training tasks, then selection.
    # Selection waits until every training task has succeeded.
    prepare >> training >> select
