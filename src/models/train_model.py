"""Train candidate regression models and select the best one."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    DAILY_RENTALS_FILE,
    METRICS_FILE,
    MODEL_FILE,
    MODEL_SCORES_FILE,
    RAW_DATA_FILE,
    TARGET_COLUMN,
)
from src.data.make_dataset import make_dataset

FEATURE_COLUMNS = [
    "year",
    "month",
    "day_of_month",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "season",
    "is_working_day",
    "weather_situation",
    "temp",
    "atemp",
    "humidity",
    "windspeed",
]

CATEGORICAL_FEATURES = ["month", "day_of_week", "season", "weather_situation"]
NUMERIC_FEATURES = [
    "year",
    "day_of_month",
    "is_weekend",
    "is_holiday",
    "is_working_day",
    "temp",
    "atemp",
    "humidity",
    "windspeed",
]


def load_training_data(data_path: Path = DAILY_RENTALS_FILE) -> pd.DataFrame:
    """Load the processed dataset, creating it from raw trips if needed."""
    if not data_path.exists():
        return make_dataset(RAW_DATA_FILE, data_path)

    return pd.read_csv(data_path, parse_dates=["date"])


def split_train_test(data: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time so future dates are evaluated on held-out past chronology."""
    if not 0 < test_size < 1:
        msg = "test_size must be between 0 and 1"
        raise ValueError(msg)

    if len(data) < 5:
        msg = "At least 5 daily rows are required for a train/test split"
        raise ValueError(msg)

    split_index = max(1, int(len(data) * (1 - test_size)))
    split_index = min(split_index, len(data) - 1)
    sorted_data = data.sort_values("date")

    return sorted_data.iloc[:split_index], sorted_data.iloc[split_index:]


def build_preprocessor() -> ColumnTransformer:
    """Build shared feature preprocessing for all candidate models."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        sparse_threshold=0,
    )


def candidate_models() -> dict[str, object]:
    """Return candidate regressors to compare."""
    return {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            min_samples_leaf=3,
        ),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }


def build_model(regressor: object) -> Pipeline:
    """Build a preprocessing and regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", regressor),
        ]
    )


def evaluate_model(model: Pipeline, data: pd.DataFrame, prefix: str = "") -> dict[str, float]:
    """Calculate regression metrics for a dataset."""
    predictions = model.predict(data[FEATURE_COLUMNS])
    target = data[TARGET_COLUMN]
    mse = mean_squared_error(target, predictions)

    return {
        f"{prefix}mae": float(mean_absolute_error(target, predictions)),
        f"{prefix}mse": float(mse),
        f"{prefix}rmse": float(mse**0.5),
        f"{prefix}r2": float(r2_score(target, predictions)),
    }


def train_and_select_best_model(
    data_path: Path = DAILY_RENTALS_FILE,
    model_path: Path = MODEL_FILE,
    metrics_path: Path = METRICS_FILE,
    scores_path: Path = MODEL_SCORES_FILE,
    test_size: float = 0.2,
) -> dict[str, str | float | int]:
    """Train candidate models, save their scores, and persist the best model."""
    data = load_training_data(data_path)
    train_data, test_data = split_train_test(data, test_size)

    results = []
    fitted_models = {}

    for model_name, regressor in candidate_models().items():
        model = build_model(regressor)
        model.fit(train_data[FEATURE_COLUMNS], train_data[TARGET_COLUMN])

        metrics = {
            **evaluate_model(model, train_data, prefix="train_"),
            **evaluate_model(model, test_data, prefix="test_"),
        }
        metrics["rmse_gap"] = metrics["test_rmse"] - metrics["train_rmse"]
        metrics["r2_gap"] = metrics["train_r2"] - metrics["test_r2"]
        metrics.update(
            {
                "model": model_name,
                "train_rows": len(train_data),
                "test_rows": len(test_data),
            }
        )
        results.append(metrics)
        fitted_models[model_name] = model

    scores = pd.DataFrame(results).sort_values("test_rmse", ascending=True)
    best_result = {
        key: value.item() if hasattr(value, "item") else value
        for key, value in scores.iloc[0].to_dict().items()
    }
    best_model_name = str(best_result["model"])
    best_model = fitted_models[best_model_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, model_path)
    scores.to_csv(scores_path, index=False)
    metrics_path.write_text(json.dumps(best_result, indent=2) + "\n", encoding="utf-8")

    return best_result


def train_model(
    data_path: Path = DAILY_RENTALS_FILE,
    model_path: Path = MODEL_FILE,
    metrics_path: Path = METRICS_FILE,
    test_size: float = 0.2,
) -> dict[str, str | float | int]:
    """Backward-compatible wrapper for training and selecting the best model."""
    return train_and_select_best_model(data_path, model_path, metrics_path, test_size=test_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train candidate models and save the best one.")
    parser.add_argument("--data", type=Path, default=DAILY_RENTALS_FILE)
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--metrics", type=Path, default=METRICS_FILE)
    parser.add_argument("--scores", type=Path, default=MODEL_SCORES_FILE)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    best_result = train_and_select_best_model(
        data_path=args.data,
        model_path=args.model,
        metrics_path=args.metrics,
        scores_path=args.scores,
        test_size=args.test_size,
    )
    print(json.dumps(best_result, indent=2))


if __name__ == "__main__":
    main()
