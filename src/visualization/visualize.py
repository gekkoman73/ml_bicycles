"""Plotting helpers for reports and notebooks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DAILY_RENTALS_FILE, FIGURES_DIR


def plot_daily_rentals(
    data_path: Path = DAILY_RENTALS_FILE,
    output_path: Path = FIGURES_DIR / "daily_rentals.png",
) -> Path:
    """Create a simple daily rental count line chart."""
    import matplotlib.pyplot as plt

    data = pd.read_csv(data_path, parse_dates=["date"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(data["date"], data["rental_count"], marker="o")
    axis.set_title("Daily Capital Bikeshare Rentals")
    axis.set_xlabel("Date")
    axis.set_ylabel("Rental count")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return output_path
