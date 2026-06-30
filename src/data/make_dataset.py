"""Create modeling datasets from raw daily bike share data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DAILY_RENTALS_FILE, RAW_DATA_FILE
from src.features.build_features import add_date_features

RAW_COLUMN_MAP = {
    "dteday": "date",
    "rentals": "rental_count",
    "workingday": "is_working_day",
    "weathersit": "weather_situation",
    "hum": "humidity",
}


def load_raw_daily_data(input_path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load the raw daily bike share dataset."""
    if not input_path.exists():
        msg = f"Raw data file not found: {input_path}"
        raise FileNotFoundError(msg)

    return pd.read_csv(input_path)


def build_daily_rentals(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Standardize the daily source data for modeling."""
    daily = raw_data.rename(columns=RAW_COLUMN_MAP).copy()
    daily["date"] = pd.to_datetime(daily["date"], format="%m/%d/%Y").dt.normalize()
    daily = daily.drop(
        columns=["instant", "yr", "mnth", "holiday", "weekday"], errors="ignore"
    )
    daily = add_date_features(daily)

    return daily.sort_values("date")


def make_dataset(
    input_path: Path = RAW_DATA_FILE,
    output_path: Path = DAILY_RENTALS_FILE,
) -> pd.DataFrame:
    """Build and save the processed daily rental dataset."""
    raw_data = load_raw_daily_data(input_path)
    daily_rentals = build_daily_rentals(raw_data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily_rentals.to_csv(output_path, index=False)
    return daily_rentals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create daily bike rental dataset.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_FILE)
    parser.add_argument("--output", type=Path, default=DAILY_RENTALS_FILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = make_dataset(args.input, args.output)
    print(f"Saved {len(dataset)} daily rows to {args.output}")


if __name__ == "__main__":
    main()
