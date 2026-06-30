"""Run inference with a trained bike rental demand model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODEL_FILE
from src.features.build_features import add_date_features
from src.models.train_model import FEATURE_COLUMNS

DEFAULT_PREDICTION_VALUES = {
    "season": 1,
    "is_working_day": 1,
    "weather_situation": 1,
    "temp": 0.5,
    "atemp": 0.5,
    "humidity": 0.6,
    "windspeed": 0.2,
}


def load_model(model_path: Path = MODEL_FILE):
    """Load a trained model pipeline."""
    if not model_path.exists():
        msg = f"Model file not found: {model_path}. Run `make train` first."
        raise FileNotFoundError(msg)

    return joblib.load(model_path)


def predict_for_dates(dates: list[str], model_path: Path = MODEL_FILE) -> pd.DataFrame:
    """Predict daily bike rental demand for one or more dates."""
    model = load_model(model_path)
    prediction_data = add_date_features(pd.DataFrame({"date": pd.to_datetime(dates)}))
    prediction_data = prediction_data.assign(**DEFAULT_PREDICTION_VALUES)
    prediction_data["predicted_rental_count"] = model.predict(prediction_data[FEATURE_COLUMNS])
    prediction_data["predicted_rental_count"] = prediction_data["predicted_rental_count"].round().astype(int)

    return prediction_data[["date", "predicted_rental_count"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict bike rental demand for dates.")
    parser.add_argument("dates", nargs="+", help="Dates to predict, for example 2012-01-01")
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = predict_for_dates(args.dates, args.model)
    print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
