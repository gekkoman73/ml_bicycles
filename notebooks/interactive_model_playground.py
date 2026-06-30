"""Interactive playground for trying bike rental models in Cursor.

This file is intentionally script-like. Select any block of code and run it in
Cursor's Interactive Window with Cmd + Enter.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split


PROJECT_DIR = Path("/Users/niko_macbook/Documents/DataLumina/ml_bicycles")
DATA_PATH = PROJECT_DIR / "data" / "raw" / "daily-bike-share.csv"

# Select and run this block first.
df = pd.read_csv(DATA_PATH)
df.head()

# Inspect columns and basic data quality.
df.columns
df.info()
df.describe()
df.isna().sum()

# Build y as the dependent variable and X as independent variables.
y = df["rentals"]

categorical_cols = [
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
]

numeric_cols = [
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

X = df[categorical_cols + numeric_cols].copy()
X[categorical_cols] = X[categorical_cols].astype("category")
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)
X.head()


# Chronological split is better for time-based demand prediction.
split_index = int(len(df) * 0.8)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


# Optional random split for quick experimentation only.
X_train_random, X_test_random, y_train_random, y_test_random = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


def score_model(model, X_train, X_test, y_train, y_test):
    """Fit a model and return train/test RMSE and R2."""
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    return {
        "train_rmse": mean_squared_error(y_train, train_pred) ** 0.5,
        "test_rmse": mean_squared_error(y_test, test_pred) ** 0.5,
        "train_r2": r2_score(y_train, train_pred),
        "test_r2": r2_score(y_test, test_pred),
    }


models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42,
    ),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

scores = {
    name: score_model(model, X_train, X_test, y_train, y_test)
    for name, model in models.items()
}

scores_df = pd.DataFrame(scores).T.sort_values("test_rmse")
scores_df


best_model_name = scores_df.index[0]
best_model_name


# Tune Random Forest with time-series cross-validation.
rf_param_grid = {
    "n_estimators": [200, 400],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 3, 5],
}

rf_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=rf_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=TimeSeriesSplit(n_splits=3),
    n_jobs=-1,
)

rf_search.fit(X_train, y_train)
rf_search.best_params_
rf_search.best_score_


tuned_rf = rf_search.best_estimator_
tuned_rf_score = score_model(tuned_rf, X_train, X_test, y_train, y_test)
tuned_rf_score


# Plot actual vs predicted for any selected model.
model = GradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

plt.figure(figsize=(12, 5))
plt.plot(df["dteday"].iloc[split_index:], y_test.values, label="Actual")
plt.plot(df["dteday"].iloc[split_index:], y_pred, label="Predicted")
plt.title("Actual vs Predicted Bike Rentals")
plt.xlabel("Date")
plt.ylabel("Rentals")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# Residual diagnostics.
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals)
plt.axhline(0, color="black", linewidth=1)
plt.title("Residuals vs Predictions")
plt.xlabel("Predicted rentals")
plt.ylabel("Residuals")
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))
plt.hist(residuals, bins=25)
plt.axvline(0, color="black", linewidth=1)
plt.title("Residual Distribution")
plt.xlabel("Residuals")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
