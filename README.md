# House Price Prediction: Airflow, MLflow and FastAPI

Predicts the median house value of a California district. Airflow runs the
pipeline, MLflow tracks the runs and stores the best model, and FastAPI serves it.

    prepare_data -> train_model_1..4 -> select_best_model -> MLflow registry -> FastAPI

## Project files

| Path | Purpose |
|---|---|
| `dags/house_price_dag.py` | Airflow DAG |
| `src/config.py` | Settings and hyperparameter search space |
| `src/data.py` | Downloads and splits the data, creates the MLflow experiment |
| `src/train.py` | Trains one combination and logs one MLflow run |
| `src/select_best.py` | Finds, tests and registers the best run |
| `app/main.py` | FastAPI app with `POST /predict` |
| `requirements.txt` | ML and API packages |
| `requirements-airflow.txt` | Airflow packages (separate environment) |
| `house_price_mlops.ipynb` | Colab notebook that runs the whole project |

## Data

[California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices)
from Kaggle. The notebook downloads it with `kagglehub`; if that fails, `src/data.py` uses a public copy of the same file. Split: 60% train, 20% validation, 20% test.

## Model selection

Price is a continuous number, so this is regression and the metrics are RMSE, MAE
and R2 rather than accuracy or F1. The run with the lowest validation RMSE wins.
It is then scored once on the test set and registered as
`house-price-model@champion`.

## Run it (Linux, macOS, WSL2 or Google Colab)

Open `house_price_mlops.ipynb` in Google Colab and run every cell in order. To run by hand, from this folder:

```bash
pip install uv
uv venv --python 3.12 .venv-ml
uv pip install --python .venv-ml/bin/python -r requirements.txt
uv venv --python 3.12 .venv-airflow
uv pip install --python .venv-airflow/bin/python -r requirements-airflow.txt

# Terminal 1: MLflow at http://127.0.0.1:5001
mkdir -p mlflow_store
.venv-ml/bin/mlflow server --port 5001 \
  --backend-store-uri sqlite:///mlflow_store/mlflow.db \
  --artifacts-destination mlflow_store/artifacts

# Terminal 2: Airflow at http://127.0.0.1:8081
export PATH="$PWD/.venv-airflow/bin:$PATH" PROJECT_DIR="$PWD"
export AIRFLOW_HOME="$PWD/airflow_home" AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False AIRFLOW__API__PORT=8081
export AIRFLOW__CORE__EXECUTION_API_SERVER_URL=http://localhost:8081/execution/
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
airflow standalone
# Open the Airflow page, switch on house_price_pipeline and trigger it.

# Terminal 3, once the DAG has finished: Swagger UI at http://127.0.0.1:8000/docs
.venv-ml/bin/uvicorn app.main:app --port 8000
```

## Prediction endpoint

`POST http://127.0.0.1:8000/predict`

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "longitude": -121.95, "latitude": 37.35, "housing_median_age": 27,
  "total_rooms": 2875, "total_bedrooms": 540, "population": 1432,
  "households": 515, "median_income": 5.1234, "ocean_proximity": "<1H OCEAN"
}'
```

## Limits

The data is from the 1990 census and house values are capped at about $500,000,
so predictions do not reflect today's prices.
