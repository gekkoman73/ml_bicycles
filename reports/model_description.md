# Model Selection Description

## Goal

Predict the number of bike rentals for a given day.

The current training pipeline compares multiple supervised regression models on the processed daily
bike share dataset and saves the best-performing model.

## Regression Setup

The model task is supervised regression:

```text
y = Xβ + ε
```

Where:

- `y` is the dependent variable, also called the target.
- `X` is the independent variable matrix, also called the feature matrix.
- `β` is the set of fitted model parameters for linear models.
- `ε` is the unexplained error.

## Dependent Variable: y

The dependent variable is:

```text
y = rental_count
```

This is the daily number of bike rentals. In the raw dataset this column is named `rentals`; during
dataset processing it is renamed to `rental_count`.

## Independent Variables: X

The independent variables are:

```text
X = [
  year,
  month,
  day_of_month,
  day_of_week,
  is_weekend,
  is_holiday,
  season,
  is_working_day,
  weather_situation,
  temp,
  atemp,
  humidity,
  windspeed
]
```

Categorical features:

```text
month
day_of_week
season
weather_situation
```

These are one-hot encoded before fitting the model.

Numeric features:

```text
year
day_of_month
is_weekend
is_holiday
is_working_day
temp
atemp
humidity
windspeed
```

These are passed directly into the model.

## Training Approach

Each candidate model uses the same chronological train/test split:

- Training data: first 80% of dates
- Test data: final 20% of dates

This is preferable to a random split because bike rentals are time-dependent and we want to test on
future dates relative to the training data.

## Candidate Models

The training function compares:

```text
linear_regression
ridge
random_forest
gradient_boosting
```

Each candidate is trained using the same `X` and `y`.

The best model is selected by lowest test-set RMSE.

Saved outputs:

```text
models/best_model.joblib
models/best_model_metrics.json
models/model_scores.csv
```

## Current Metrics

Latest model-selection metrics are saved in:

```text
models/best_model_metrics.json
```

The saved score table includes:

```text
train_MAE
train_MSE
train_RMSE
train_R2
test_MAE
test_MSE
test_RMSE
test_R2
RMSE gap
R2 gap
```

The train/test gaps help diagnose overfitting. A large positive RMSE gap means the model performs
much better on training data than on future test data.

Brier score is not used because this is a regression problem with a continuous target. Brier score
is intended for probabilistic classification.

## Interpretation

The model estimates how daily rental demand changes with calendar and weather conditions.

For example:

- Rentals usually increase or decrease depending on season and month.
- Poor weather situations can reduce demand.
- Temperature, humidity, and windspeed influence how attractive biking is on a given day.
- Working days, weekends, and holidays affect commuter and leisure demand differently.

## Limitations

The simple linear models assume a mostly linear relationship between the features and rental count,
but real bike demand can be nonlinear. Tree-based models can capture more nonlinear behavior, but
they can also overfit if the dataset is small.

Important limitations:

- `temp` and `atemp` are highly related, so they may add redundant information.
- The model does not include lag features, such as rentals yesterday or last week.
- The model does not include event data, station availability, pricing, or operational constraints.
- Weather values are expected to be known for prediction; future predictions would need forecasted
  weather data.

## Possible Improvements

Useful next model iterations:

- Tune Random Forest and Gradient Boosting hyperparameters.
- Add lag features if historical rentals are available at prediction time.
- Add interaction features, such as temperature multiplied by weather situation.
- Evaluate features with cross-validation designed for time series.
