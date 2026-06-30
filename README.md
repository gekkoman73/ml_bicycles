# ML Bicycles

Machine learning project for predicting daily Capital Bikeshare rental demand.

The training pipeline compares several regression models on a daily bike share dataset. The raw
source data is already daily-level and includes calendar and weather fields, so the project
standardizes column names and adds extra date features such as day of month, weekend, and US federal
holiday flags.

The model uses weather fields from the input CSV, including temperature, humidity, windspeed, and
weather situation.

## Project Structure

```text
.
├── data
│   ├── external
│   ├── interim
│   ├── processed
│   └── raw
├── docs
├── models
├── notebooks
├── pipeline
├── references
├── reports
│   └── figures
└── src
    ├── config.py
    ├── data
    │   └── make_dataset.py
    ├── features
    │   └── build_features.py
    ├── models
    │   ├── predict_model.py
    │   └── train_model.py
    └── visualization
        └── visualize.py
```

## Setup

```bash
uv sync
```

Register this project's `uv` environment as a Cursor/Jupyter kernel:

```bash
uv run python -m ipykernel install --user --name ml-bicycles --display-name "Python (ml-bicycles)"
```

In Cursor, select the `Python (ml-bicycles)` kernel or the interpreter at `.venv/bin/python`.

## Usage

Build the processed daily dataset:

```bash
uv run make-dataset
```

Train candidate models and save the best one:

```bash
uv run train-model
```

Predict rentals for a date:

```bash
uv run predict-model 2012-01-01
```

Create model diagnostic plots:

```bash
uv run model-diagnostics
```

The best trained model is saved to `models/best_model.joblib`. All candidate scores are saved to
`models/model_scores.csv`, and the winning model metrics are saved to
`models/best_model_metrics.json`.

The model description is available at `reports/model_description.md`.

## Cursor Interactive Workflow

This project is designed for Cursor plus `uv`; no `.vscode` workspace config is required.

For selected-code execution:

1. Open a Python file such as `src/data/make_dataset.py`.
2. Select the lines you want to run.
3. Press `Cmd + Enter`.
4. Make sure the Interactive Window kernel is `Python (ml-bicycles)` or `.venv`.

Variables stay in memory while the same Interactive Window kernel is running. If variables seem to
disappear, check that the kernel has not restarted and that the selected code is running in the
project `.venv`.

Useful checks inside the Interactive Window:

```python
import sys
print(sys.executable)
%whos
```

The Python executable should be inside this project:

```text
.venv/bin/python
```

## Data

The raw trip CSV is stored at:

```text
data/raw/daily-bike-share.csv
```

The processed modeling dataset is generated at:

```text
data/processed/daily_bike_rentals.csv
```
