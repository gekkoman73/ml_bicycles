"""Feature engineering for bike rental demand models."""

from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


def _holiday_dates(dates: pd.Series) -> set[pd.Timestamp]:
    """Return US federal holiday dates covering the input date range."""
    if dates.empty:
        return set()

    calendar = USFederalHolidayCalendar()
    holidays = calendar.holidays(start=dates.min(), end=dates.max())
    return set(pd.to_datetime(holidays).normalize())


def add_date_features(data: pd.DataFrame, date_column: str = "date") -> pd.DataFrame:
    """Add calendar features available before the rental date."""
    featured = data.copy()
    featured[date_column] = pd.to_datetime(featured[date_column]).dt.normalize()

    dates = featured[date_column]
    holidays = _holiday_dates(dates)

    featured["year"] = dates.dt.year
    featured["month"] = dates.dt.month
    featured["day_of_month"] = dates.dt.day
    featured["day_of_week"] = dates.dt.dayofweek
    featured["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype(int)
    featured["is_holiday"] = dates.isin(holidays).astype(int)

    return featured
