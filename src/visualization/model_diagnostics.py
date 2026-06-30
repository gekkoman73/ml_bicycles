"""Create diagnostics for the saved best regression model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DAILY_RENTALS_FILE, FIGURES_DIR, MODEL_FILE, REPORTS_DIR, TARGET_COLUMN
from src.models.train_model import FEATURE_COLUMNS, load_training_data, split_train_test

DIAGNOSTIC_PREDICTIONS_FILE = REPORTS_DIR / "model_diagnostic_predictions.csv"


def load_best_model(model_path: Path = MODEL_FILE):
    """Load the persisted best model."""
    if not model_path.exists():
        msg = f"Model file not found: {model_path}. Run `uv run train-model` first."
        raise FileNotFoundError(msg)

    return joblib.load(model_path)


def build_diagnostic_predictions(
    data_path: Path = DAILY_RENTALS_FILE,
    model_path: Path = MODEL_FILE,
    test_size: float = 0.2,
) -> pd.DataFrame:
    """Return actuals, predictions, and residuals for the held-out test period."""
    data = load_training_data(data_path)
    _, test_data = split_train_test(data, test_size)
    model = load_best_model(model_path)

    diagnostics = test_data[["date", TARGET_COLUMN]].copy()
    diagnostics["prediction"] = model.predict(test_data[FEATURE_COLUMNS])
    diagnostics["residual"] = diagnostics[TARGET_COLUMN] - diagnostics["prediction"]
    diagnostics["absolute_error"] = diagnostics["residual"].abs()

    return diagnostics


def plot_actual_vs_predicted(diagnostics: pd.DataFrame, output_path: Path) -> Path:
    """Plot actual and predicted rentals over the test period."""
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(diagnostics["date"], diagnostics[TARGET_COLUMN], label="Actual", linewidth=2)
    axis.plot(diagnostics["date"], diagnostics["prediction"], label="Predicted", linewidth=2)
    axis.set_title("Actual vs Predicted Daily Bike Rentals")
    axis.set_xlabel("Date")
    axis.set_ylabel("Rental count")
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_residuals_over_time(diagnostics: pd.DataFrame, output_path: Path) -> Path:
    """Plot residuals across the held-out test period."""
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.axhline(0, color="black", linewidth=1)
    axis.scatter(diagnostics["date"], diagnostics["residual"], alpha=0.8)
    axis.set_title("Prediction Residuals Over Time")
    axis.set_xlabel("Date")
    axis.set_ylabel("Residual: actual - predicted rentals")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_residual_distribution(diagnostics: pd.DataFrame, output_path: Path) -> Path:
    """Plot distribution of held-out residuals."""
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(diagnostics["residual"], bins=25)
    axis.axvline(0, color="black", linewidth=1)
    axis.set_title("Distribution of Prediction Residuals")
    axis.set_xlabel("Residual: actual - predicted rentals")
    axis.set_ylabel("Number of test days")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_predicted_vs_actual_scatter(diagnostics: pd.DataFrame, output_path: Path) -> Path:
    """Plot predicted rentals against actual rentals."""
    axis_min = min(diagnostics[TARGET_COLUMN].min(), diagnostics["prediction"].min())
    axis_max = max(diagnostics[TARGET_COLUMN].max(), diagnostics["prediction"].max())

    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(diagnostics[TARGET_COLUMN], diagnostics["prediction"], alpha=0.8)
    axis.plot([axis_min, axis_max], [axis_min, axis_max], color="black", linewidth=1)
    axis.set_title("Predicted vs Actual Daily Rentals")
    axis.set_xlabel("Actual rental count")
    axis.set_ylabel("Predicted rental count")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def create_model_diagnostics(
    data_path: Path = DAILY_RENTALS_FILE,
    model_path: Path = MODEL_FILE,
    output_dir: Path = FIGURES_DIR,
    predictions_path: Path = DIAGNOSTIC_PREDICTIONS_FILE,
    test_size: float = 0.2,
) -> list[Path]:
    """Create diagnostic data and figures for the saved best model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    diagnostics = build_diagnostic_predictions(data_path, model_path, test_size)
    diagnostics.to_csv(predictions_path, index=False)

    figure_paths = [
        plot_actual_vs_predicted(diagnostics, output_dir / "actual_vs_predicted.png"),
        plot_residuals_over_time(diagnostics, output_dir / "residuals_over_time.png"),
        plot_residual_distribution(diagnostics, output_dir / "residual_distribution.png"),
        plot_predicted_vs_actual_scatter(diagnostics, output_dir / "predicted_vs_actual.png"),
    ]

    return [predictions_path, *figure_paths]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create diagnostics for the saved best model.")
    parser.add_argument("--data", type=Path, default=DAILY_RENTALS_FILE)
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--predictions", type=Path, default=DIAGNOSTIC_PREDICTIONS_FILE)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = create_model_diagnostics(
        data_path=args.data,
        model_path=args.model,
        output_dir=args.output_dir,
        predictions_path=args.predictions,
        test_size=args.test_size,
    )
    print("Saved diagnostics:")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
