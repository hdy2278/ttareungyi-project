from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
TARGET_COLUMN = "Rented Bike Count"
REQUIRED_COLUMNS = {"Date", "Hour", TARGET_COLUMN}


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
    missing_columns = REQUIRED_COLUMNS.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    dates = pd.to_datetime(
        dataframe["Date"],
        format="%d/%m/%Y",
        errors="coerce",
    )
    hours = pd.to_numeric(dataframe["Hour"], errors="coerce")
    target = pd.to_numeric(dataframe[TARGET_COLUMN], errors="coerce")

    if dates.isna().any():
        raise ValueError("Date contains missing or invalid values.")
    if hours.isna().any() or ((hours < 0) | (hours >= 24)).any():
        raise ValueError("Hour must contain numeric values from 0 to 23.")
    if target.isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains missing or invalid values.")

    features = dataframe.drop(
        columns=["Date", "Hour", TARGET_COLUMN]
    ).copy()
    weekdays = dates.dt.day_of_week
    months = dates.dt.month
    features["Hour_sin"] = np.sin(2 * np.pi * hours / 24)
    features["Hour_cos"] = np.cos(2 * np.pi * hours / 24)
    features["Weekday_sin"] = np.sin(2 * np.pi * weekdays / 7)
    features["Weekday_cos"] = np.cos(2 * np.pi * weekdays / 7)
    features["Month_sin"] = np.sin(2 * np.pi * (months - 1) / 12)
    features["Month_cos"] = np.cos(2 * np.pi * (months - 1) / 12)

    categorical_columns = [
        column
        for column in ("Seasons", "Holiday", "Functioning Day")
        if column in features.columns
    ]
    for column in categorical_columns:
        features[column] = (
            features[column].astype("string").fillna("Unknown").astype(str)
        )

    numeric_columns = features.select_dtypes(include=[np.number]).columns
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

if __name__ == "__main__":
    main()
