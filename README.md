# Credit Risk Modeling

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Web%20API-green)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue)
![DVC](https://img.shields.io/badge/DVC-Pipeline-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

An end-to-end credit risk machine learning project that predicts whether a loan applicant is likely to repay or default. The repository combines data preprocessing, recurrent neural network training, experiment tracking, model evaluation, data version control, and FastAPI deployment.

> **Current limitation:** the FastAPI implementation contains a mock prediction model and does not load the saved TensorFlow model. The mock is intended as a temporary fallback while TensorFlow model compatibility is resolved. The metrics below describe the latest recorded model evaluation, not the mock API.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [ML Pipeline](#ml-pipeline)
- [Model](#model)
- [Evaluation Results](#evaluation-results)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Running the DVC Pipeline](#running-the-dvc-pipeline)
- [Running the API](#running-the-api)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)
- [MLflow and Experiment Tracking](#mlflow-and-experiment-tracking)
- [Known Limitations](#known-limitations)
- [Development and Testing](#development-and-testing)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

This project classifies German credit applicants as **good** or **bad** credit risks using demographic and financial attributes. It includes:

- reproducible data ingestion and train/test splitting;
- missing-value handling and categorical feature encoding;
- feature scaling and 24-timestep LSTM input preparation;
- Optuna hyperparameter optimization;
- TensorFlow/Keras model training;
- MLflow experiment and model tracking;
- DVC pipeline orchestration;
- performance reports and visualizations;
- a FastAPI web form and REST endpoint.

## Dataset

The project uses the German Credit Dataset through `notebooks/german_credit_data.csv`. The original data contains 1,000 records and 21 columns.

| Category | Example features |
|---|---|
| Demographics | `Age`, `Sex`, `Job` |
| Financial | `Credit amount`, `Duration`, `Saving accounts`, `Checking account` |
| Housing | `Housing` |
| Loan purpose | `Purpose` |
| Target | `Risk`: `good` or `bad` |

The pipeline splits the dataset into training and test sets, handles missing values, converts boolean features to numeric values, and maps the target to `good = 1` and `bad = 0`.

## Repository Structure

```text
Credit-Risk-Modeling/
├── config.yaml                 # TensorFlow model configuration
├── params.yaml                 # DVC data and model parameters
├── dvc.yaml                    # Reproducible pipeline definition
├── mlflow_config.yaml          # MLflow settings
├── dvc.lock                    # Locked pipeline dependencies and outputs
├── requirements.txt            # Python dependencies
├── setup.py                    # Local src package setup
├── notebooks/
│   ├── credit.ipynb            # Data exploration and modeling
│   ├── german_credit_data.csv  # German credit dataset
│   └── data_processing.csv     # Processed source data
├── src/
│   ├── data/                   # Ingestion and preprocessing
│   ├── features/               # Feature engineering
│   ├── model/                  # Training, evaluation, and registry
│   └── visualization/          # Dataset and model visualizations
├── fast_api/
│   ├── app.py                  # FastAPI application
│   ├── templates/              # Web interface
│   ├── static/                 # CSS and JavaScript
│   └── load_model_test.py      # Model-loading smoke test
├── models/                     # Generated model and scaler artifacts
├── datas/                      # Generated raw, interim, and processed data
├── reports/
│   ├── metrics.json            # Latest evaluation metrics
│   └── experiment_info.json    # MLflow run and model metadata
├── docs/                       # Sphinx documentation sources
├── mlruns/                     # Local MLflow tracking files
└── project_image/              # Project diagrams
```

## ML Pipeline

DVC defines the following stages:

1. **Data ingestion** — reads the source CSV and creates train/test splits.
2. **Data preprocessing** — cleans and prepares the split datasets.
3. **Feature engineering** — encodes and scales features and creates model inputs.
4. **Model training** — runs Optuna trials and trains an LSTM model.
5. **Model evaluation** — calculates metrics and creates ROC, precision-recall, confusion-matrix, and prediction-distribution plots.
6. **Model prediction** — generates predictions for test records.
7. **Model registration** — registers the trained model with MLflow.
8. **Production model management** — creates a production model artifact.
9. **Data visualization** — creates exploratory data visualizations.
10. **API model testing** — checks whether API model artifacts can be loaded.
11. **Documentation** — builds the Sphinx documentation.

The pipeline entry point is `dvc.yaml`, with execution parameters in `params.yaml` and model settings in `config.yaml`.

## Model

The primary model is a TensorFlow/Keras recurrent neural network:

- configurable `LSTM` or `SimpleRNN` input layer;
- 64 recurrent units by default;
- configurable TanH/ReLU activations;
- 30% dropout by default;
- batch normalization;
- dense layers;
- sigmoid output for binary probability;
- binary cross-entropy loss;
- Adam optimizer;
- early stopping and learning-rate reduction;
- Optuna-based hyperparameter search.

Training preparation reshapes model input to `(samples, 24, 1)`.

## Evaluation Results

The latest saved test-set metrics are in `reports/metrics.json`:

| Metric | Value |
|---|---:|
| Accuracy | 68.8% |
| Precision | 68.8% |
| Recall | 100.0% |
| F1-score | 81.52% |
| ROC AUC | 54.70% |
| Specificity | 0.0% |

Confusion matrix:

|  | Predicted bad | Predicted good |
|---|---:|---:|
| **Actual bad** | 0 | 78 |
| **Actual good** | 0 | 172 |

The current model predicts every test record as positive (good credit), so its 68.8% accuracy is only the class prior and is not evidence of good discrimination. Recall and F1 appear high because precision and specificity are not being considered together. ROC AUC is close to random. The model should not be used for real lending decisions until it is rebalanced, retrained, and validated on a representative holdout set.

## Technology Stack

- **Python** — pipeline implementation
- **Pandas and NumPy** — data manipulation
- **scikit-learn** — preprocessing and metrics
- **TensorFlow/Keras** — recurrent neural network
- **Optuna** — hyperparameter tuning
- **MLflow** — experiment and model tracking
- **DVC** — pipeline and data versioning
- **FastAPI** — web API
- **Jinja2** — HTML interface
- **Uvicorn** — ASGI server
- **Seaborn and Matplotlib** — visualization
- **Sphinx** — documentation

## Installation

### Prerequisites

- Python 3.8 or newer
- `pip`
- Optional: DVC, MLflow, and Git

### Setup

```bash
git clone https://github.com/alhasanmolla/Credit-Risk-Modeling.git
cd Credit-Risk-Modeling

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

## Running the DVC Pipeline

Install DVC first if it is not already available:

```bash
pip install dvc
dvc repro
```

Run or reproduce an individual stage:

```bash
dvc repro data_ingestion
dvc repro feature_engineering
dvc repro model_training
dvc repro model_evaluation
```

Display pipeline status:

```bash
dvc status
dvc dag
```

Expected major artifacts include `models/rnn_model.h5`, `models/feature_scaler.pkl`, `reports/metrics.json`, `reports/experiment_info.json`, and `reports/predictions.csv`. Artifact availability depends on pipeline execution and DVC cache state.

## Running the API

The API must be started from the `fast_api` directory because relative template and model paths are repository-relative.

```bash
cd fast_api
python app.py
```

The service starts at:

- Web interface: `http://localhost:8000`
- Health check: `http://localhost:8000/health`
- Swagger UI: `http://localhost:8000/docs`
- API metadata: `http://localhost:8000/api/docs`

## API Endpoints

### Health

```bash
curl http://localhost:8000/health
```

### Single prediction

```bash
curl -X POST "http://localhost:8000/predict/single" \
  -F "age=25" \
  -F "sex=male" \
  -F "job=2" \
  -F "housing=own" \
  -F "saving_accounts=little" \
  -F "checking_account=moderate" \
  -F "credit_amount=1000" \
  -F "duration=24" \
  -F "purpose=car"
```

Example response shape:

```json
{
  "status": "success",
  "prediction": 1,
  "probability": 0.85,
  "risk_level": "Low Risk"
}
```

No batch prediction endpoint is currently implemented in `fast_api/app.py`.

## Configuration

Default model settings are defined in `config.yaml`:

```yaml
input_dim: 5000
epochs: 20
batch_size: 32
units: 64
dropout: 0.3
activation: tanh
rnn_type: LSTM
lr: 0.001
clipnorm: 1.0
l2: 0.0001
patience: 5
```

`params.yaml` also controls the 25% test split and feature engineering:

```yaml
data_ingestion:
  test_size: 0.25

feature_engineering:
  max_features: 50
```

Training and evaluation scripts can differ from these defaults, so update both configuration files and `dvc.yaml` when changing a stage contract.

## MLflow and Experiment Tracking

Training and evaluation data can be sent to a local or configured MLflow tracking server. Settings are in `mlflow_config.yaml`.

To start a local UI:

```bash
mlflow ui
```

Then open `http://localhost:5000`. The repository's `mlruns/` directory contains local run metadata when local tracking is used.

## Known Limitations

- The FastAPI application uses a randomized mock model instead of the trained TensorFlow artifact.
- The latest model exhibits severe class imbalance and zero true negatives.
- The API scale and model feature contract are not fully synchronized.
- The API README contains several endpoints that are not implemented.
- Model and scaler artifacts may not be present unless the DVC pipeline has been run.
- The pipeline includes platform-specific documentation commands.
- This project is for research and education, not production lending decisions.

## Development and Testing

Useful repository scripts include:

```bash
python test_environment.py
python fast_api/load_model_test.py
```

Run DVC stages for end-to-end validation:

```bash
dvc repro
```

When extending the project, add tests for preprocessing, model shape, metrics, API responses, and artifact loading before enabling it for any production-like use.

## Contributing

Contributions are welcome:

1. Fork the repository.
2. Create a feature branch.
3. Make and test your changes.
4. Update documentation and configuration as needed.
5. Open a pull request.

Please include reproduction steps and test results for bug fixes or model changes.

## License

This project is licensed under the [MIT License](LICENSE).
