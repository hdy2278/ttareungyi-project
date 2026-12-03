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
    }

    training_results = []
    params = []
    for model in models:
        model_name = models[model]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        mse = np.mean((y_val - y_pred) ** 2)
        training_results.append((model_name, mse))
        # save model parameter using joblib
        params.append(joblib.dump(model, f"{model_name}.pkl"))

    # evaluation process
    evaluate_results = []
    for model in models:
        # load the paramter
        model_name = models[model]
        model = joblib.load(f"{model_name}.pkl")
        y_pred = model.predict(X_val)
        mse = np.mean((y_val - y_pred) ** 2)
        evaluate_results.append((model_name, mse))

    print("Training and Evaluation Results")
    for model_name, mse in training_results:
        print(f"{model_name}: {mse}")
    for model_name, mse in evaluate_results:
        print(f"{model_name}: {mse}")


if __name__ == "__main__":
    main()
