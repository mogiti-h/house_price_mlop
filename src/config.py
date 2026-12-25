"""Settings shared by the training, selection and serving code.

Keeping every setting in one file means the DAG, the training script and the
API always agree on names, paths and the hyperparameter search space.
"""
import os
from pathlib import Path

# Project folder (one level above src/) and where the CSV files are kept.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Dataset: California Housing Prices from Kaggle
# https://www.kaggle.com/datasets/camnugent/california-housing-prices
# The notebook downloads it from Kaggle into data/housing.csv. If that file is
# missing, src/data.py downloads this public copy of the same CSV instead.
DATA_URL = (
    "https://raw.githubusercontent.com/ageron/handson-ml2/"
    "master/datasets/housing/housing.csv"
)

# Address of the MLflow tracking server, which stores runs and models.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT = "house-price-prediction"  # groups all our runs together
MODEL_NAME = "house-price-model"        # name in the MLflow Model Registry
MODEL_ALIAS = "champion"                # label given to the best version

# The column we predict, and the columns used to predict it.
TARGET = "median_house_value"
CATEGORICAL = ["ocean_proximity"]       # text column, e.g. "INLAND"
NUMERIC = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
FEATURES = NUMERIC + CATEGORICAL

# Primary metric used to pick the best model: RMSE on the validation set.
# RMSE is the typical prediction error in dollars, so lower is better.
# (Accuracy and F1 are for classification; price is a number, so this is regression.)
PRIMARY_METRIC = "val_rmse"
SEED = 42  # fixed random seed, so results are the same every time

# Hyperparameter search space: 4 distinct combinations, each one becomes
# its own MLflow run.
#   n_estimators  = how many small trees the model builds
#   max_depth     = how deep (complex) each tree can be
#   learning_rate = how much each new tree corrects the previous ones
SEARCH_SPACE = [
    {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.10},
    {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.10},
    {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05},
    {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.10},
]
