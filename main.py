import os
from pathlib import Path

import numpy as np
import pandas as pd
import joblib


DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent
PREPROCESSING_ENABLED = True # False
TARGET_COLUMN = "Rented Bike Count"
DATE_COLUMN = "Date"
FEATURE_COLUMNS = [
    DATE_COLUMN,
    "Hour",
    "Temperature(C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Rainfall(mm)",
    "Snowfall(cm)",
    "Seasons",
    "Holiday",
]
DATE_FEATURE_COLUMNS = [
    "Weekday_sin",
    "Weekday_cos",
    "DayOfYear_sin",
    "DayOfYear_cos",
    "IsWeekend",
]
CATEGORICAL_COLUMNS = ("Seasons", "Holiday")
NUMERIC_INPUT_COLUMNS = [
    column
    for column in FEATURE_COLUMNS
    if column != DATE_COLUMN and column not in CATEGORICAL_COLUMNS
]
REQUIRED_COLUMNS = set(FEATURE_COLUMNS + [TARGET_COLUMN])


def load_dataset() -> pd.DataFrame:
    csv_files = sorted(DATA_DIR.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV dataset found in {DATA_DIR}")

    for csv_path in csv_files:
        for encoding in ("utf-8-sig", "cp949", "latin-1"):
            try:
                dataframe = pd.read_csv(csv_path, encoding=encoding)
            except UnicodeDecodeError:
                continue

            if REQUIRED_COLUMNS.issubset(dataframe.columns):
                print(f"Loaded dataset: {csv_path}")
                return dataframe
            break

    raise ValueError(
        f"No CSV in {DATA_DIR} contains the required columns: "
        f"{', '.join(sorted(REQUIRED_COLUMNS))}"
    )


def parse_dates(date_values: pd.Series) -> pd.Series:
    date_values = date_values.astype("string").str.strip()
    dates = pd.to_datetime(date_values, format="%d/%m/%Y", errors="coerce")
    invalid_dates = dates.isna()
    dates.loc[invalid_dates] = pd.to_datetime(
        date_values.loc[invalid_dates],
        format="%Y/%m/%d",
        errors="coerce",
    )
    if dates.isna().any():
        raise ValueError(
            f"{DATE_COLUMN} must use DD/MM/YYYY or YYYY/MM/DD format."
        )
    return dates


def preprocess_features(
    dataframe: pd.DataFrame,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    missing_columns = set(FEATURE_COLUMNS).difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    dates = parse_dates(dataframe[DATE_COLUMN])

    if PREPROCESSING_ENABLED:
        features = dataframe[
            [column for column in FEATURE_COLUMNS if column != DATE_COLUMN]
        ].copy()
        weekday = dates.dt.day_of_week
        day_of_year = dates.dt.day_of_year
        days_in_year = np.where(dates.dt.is_leap_year, 366, 365)
        weekday_angle = 2 * np.pi * weekday / 7
        year_angle = 2 * np.pi * (day_of_year - 1) / days_in_year
        features["Weekday_sin"] = np.sin(weekday_angle)
        features["Weekday_cos"] = np.cos(weekday_angle)
        features["DayOfYear_sin"] = np.sin(year_angle)
        features["DayOfYear_cos"] = np.cos(year_angle)
        features["IsWeekend"] = (weekday >= 5).astype(np.float64)
        numeric_columns = NUMERIC_INPUT_COLUMNS + DATE_FEATURE_COLUMNS
    else:
        features = dataframe[FEATURE_COLUMNS].copy()
        features[DATE_COLUMN] = dates.map(lambda value: value.toordinal())
        numeric_columns = NUMERIC_INPUT_COLUMNS + [DATE_COLUMN]

    for column in CATEGORICAL_COLUMNS:
        features[column] = (
            features[column].astype("string").fillna("Unknown").astype(str)
        )

    features[numeric_columns] = features[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if PREPROCESSING_ENABLED:
        features[numeric_columns] = (
            features[numeric_columns]
            .fillna(features[numeric_columns].median())
            .fillna(0)
        )
    else:
        features[numeric_columns] = features[numeric_columns].fillna(0)

    features = pd.get_dummies(
        features,
        columns=list(CATEGORICAL_COLUMNS),
        dtype=np.float64,
    )
    if feature_names is not None:
        features = features.reindex(columns=feature_names, fill_value=0)

    feature_names = features.columns.tolist()
    X = features.to_numpy(dtype=np.float64)

    if not np.isfinite(X).all():
        raise ValueError("Preprocessed features contain non-finite values.")

    return X, feature_names


def preprocess_data(
    dataframe: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"Dataset is missing required column: {TARGET_COLUMN}")

    target = pd.to_numeric(dataframe[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains missing or invalid values.")

    X, feature_names = preprocess_features(dataframe)
    y = target.to_numpy(dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError(f"{TARGET_COLUMN} contains non-finite values.")

    return X, y, feature_names


def predict_non_negative(model, features: np.ndarray) -> np.ndarray:
    predictions = np.asarray(model.predict(features), dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError("Model returned non-finite predictions.")
    return np.maximum(predictions, 0.0)


def main() -> None:

    # 데이터 프리프로세싱 
    dataframe = load_dataset()
    X, y, feature_names = preprocess_data(dataframe)
    joblib.dump(feature_names, MODEL_DIR / "feature_names.pkl")
    joblib.dump(PREPROCESSING_ENABLED, MODEL_DIR / "preprocessing_enabled.pkl")

    # 모델 학습 (Linear Regression, Kernel Ridge Regression, Random Forest Regression)
    from sklearn.model_selection import train_test_split

    from sklearn.linear_model import LinearRegression
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.ensemble import StackingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    if PREPROCESSING_ENABLED:
        from sklearn.preprocessing import StandardScaler

    # seperate train and validation data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if PREPROCESSING_ENABLED:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        joblib.dump(scaler, MODEL_DIR / "StandardScaler.pkl")
    usage_thresholds = np.quantile(y_train, [0.25, 0.75]).tolist()
    joblib.dump(usage_thresholds, MODEL_DIR / "usage_thresholds.pkl")

    # train the model
    models = {
        LinearRegression(): "Linear Regression",
        KernelRidge(): "Kernel Ridge Regression",
        RandomForestRegressor(random_state=42): "Random Forest Regression",
        StackingRegressor(
            estimators=[
                ("linear", LinearRegression()),
                ("kernel_ridge", KernelRidge()),
                ("random_forest", RandomForestRegressor(random_state=42)),
            ]
        ): "Stacking Regressor"
    }

    for model, model_name in models.items():
        model.fit(X_train, y_train)
        joblib.dump(model, MODEL_DIR / f"{model_name}.pkl")

    evaluate_results = []
    predictions = {}
    for model_name in models.values():
        model = joblib.load(MODEL_DIR / f"{model_name}.pkl")
        y_pred = predict_non_negative(model, X_val)
        predictions[model_name] = y_pred
        evaluate_results.append(
            (
                model_name,
                mean_squared_error(y_val, y_pred),
                np.sqrt(mean_squared_error(y_val, y_pred)),
                mean_absolute_error(y_val, y_pred),
                r2_score(y_val, y_pred),
            )
        )

    print("Validation Results")
    for model_name, mse, rmse, mae, r2 in evaluate_results:
        print(
            f"{model_name}: MSE={mse:.2f}, RMSE={rmse:.2f}, "
            f"MAE={mae:.2f}, R2={r2:.3f}"
        )

    import matplotlib.pyplot as plt

    plot_min = min(y_val.min(), *(pred.min() for pred in predictions.values()))
    plot_max = max(y_val.max(), *(pred.max() for pred in predictions.values()))

    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    for axis, (model_name, _, rmse, _, _) in zip(
        axes.flat, evaluate_results
    ):
        y_pred = predictions[model_name]
        axis.scatter(y_val, y_pred, alpha=0.35, s=16)
        axis.plot(
            [plot_min, plot_max],
            [plot_min, plot_max],
            "r--",
            label="Perfect prediction",
        )
        axis.set(
            xlim=(plot_min, plot_max),
            ylim=(plot_min, plot_max),
            xlabel="Actual rented bike count",
            ylabel="Predicted rented bike count",
            title=f"{model_name} (RMSE={rmse:.1f})",
        )
        axis.legend()
        axis.grid(alpha=0.2)
    figure.suptitle("Actual vs. Predicted")
    figure.tight_layout()

    residual_figure, residual_axes = plt.subplots(2, 2, figsize=(12, 10))
    for axis, (model_name, _, _, _, _) in zip(
        residual_axes.flat, evaluate_results
    ):
        residuals = predictions[model_name] - y_val
        axis.scatter(y_val, residuals, alpha=0.35, s=16)
        axis.axhline(0, color="red", linestyle="--")
        axis.set(
            xlabel="Actual rented bike count",
            ylabel="Prediction error (predicted - actual)",
            title=f"{model_name} residuals",
        )
        axis.grid(alpha=0.2)
    residual_figure.suptitle("Prediction Errors")
    residual_figure.tight_layout()
    plt.show()

    # 

if __name__ == "__main__":
    main()
