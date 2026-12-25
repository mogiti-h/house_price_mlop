"""Airflow task 1: prepare the data and create the MLflow experiment."""
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, DATA_URL, EXPERIMENT, SEED, TRACKING_URI


def prepare_data() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    raw_path = DATA_DIR / "housing.csv"

    # Use the Kaggle file if the notebook already downloaded it,
    # otherwise download the public copy of the same file.
    if not raw_path.exists():
        pd.read_csv(DATA_URL).to_csv(raw_path, index=False)

    df = pd.read_csv(raw_path).drop_duplicates()

    # Split the data three ways:
    #   train (60%)      -> the models learn from this
    #   validation (20%) -> used to compare the models and pick the best
    #   test (20%)       -> used once at the end, to check the winner fairly
    train, rest = train_test_split(df, test_size=0.4, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED)

    # Save each part so the training tasks can read them.
    for name, part in {"train": train, "val": val, "test": test}.items():
        part.to_csv(DATA_DIR / f"{name}.csv", index=False)
        print(f"{name:<5} {len(part):>6} rows")


def create_experiment() -> None:
    """Create the MLflow experiment here, once, before training starts.

    The four training tasks run at the same time. If each one tried to create
    the experiment, two could clash and a run could land in the wrong place.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)


# This block runs when Airflow calls: python -m src.data
if __name__ == "__main__":
    prepare_data()
    create_experiment()
