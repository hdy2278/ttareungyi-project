import os
from pathlib import Path

import numpy as np
import pandas as pd
import joblib


DATA_DIR = Path(__file__).resolve().parent / "data"
TARGET_COLUMN = "Rented Bike Count"
FEATURE_COLUMNS = [
    "Hour",
    "Temperature(C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Rainfall(mm)",
    "Snowfall(cm)",
    "Seasons",
    "Holiday",
    "Functioning Day",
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


def preprocess_data(
    dataframe: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]).difference(
        dataframe.columns
    )
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    target = pd.to_numeric(dataframe[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains missing or invalid values.")

    features = dataframe[FEATURE_COLUMNS].copy()

    categorical_columns = [
        column
        for column in ("Seasons", "Holiday", "Functioning Day")
    ]
    for column in categorical_columns:
        features[column] = (
            features[column].astype("string").fillna("Unknown").astype(str)
        )

    numeric_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in categorical_columns
    ]
    features[numeric_columns] = features[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    features[numeric_columns] = (
        features[numeric_columns]
        .fillna(features[numeric_columns].median())
        .fillna(0)
    )

    features = pd.get_dummies(
        features,
        columns=categorical_columns,
        dtype=np.float64,
    )
    feature_names = features.columns.tolist()
    X = features.to_numpy(dtype=np.float64)
    y = target.to_numpy(dtype=np.float64)

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Preprocessed features or target contain non-finite values.")

    return X, y, feature_names


def main() -> None:

    # 데이터 프리프로세싱 
    dataframe = load_dataset()
    X, y, feature_names = preprocess_data(dataframe)

    # 모델 학습 (Linear Regression, Kernel Ridge Regression, Random Forest Regression)
    from sklearn.model_selection import train_test_split

    from sklearn.linear_model import LinearRegression
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import StackingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    # seperate train and validation data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    joblib.dump(scaler, "StandardScaler.pkl")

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
        joblib.dump(model, f"{model_name}.pkl")

    evaluate_results = []
    predictions = {}
    for model_name in models.values():
        model = joblib.load(f"{model_name}.pkl")
        y_pred = model.predict(X_val)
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
