from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd

from train import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    MODEL_DIR,
    PREPROCESSING_ENABLED,
    load_dataset,
    parse_dates,
    preprocess_features,
    predict_non_negative,
)


MODEL_PRIORITY = (
    "Stacking Regressor",
    "Random Forest Regression",
    "Linear Regression",
    "Kernel Ridge Regression",
)
ARTIFACT_FILES = (
    "feature_names.pkl",
    "usage_thresholds.pkl",
    "preprocessing_enabled.pkl",
)


def read_date(minimum_date: date, maximum_date: date) -> date:
    while True:
        value = input("날짜 (YYYY/MM/DD): ").strip()
        try:
            selected_date = datetime.strptime(value, "%Y/%m/%d").date()
        except ValueError:
            print("날짜 형식 또는 날짜 값이 올바르지 않습니다. 예: 2018/11/30")
            continue
        if minimum_date <= selected_date <= maximum_date:
            return selected_date
        print(
            f"학습 데이터 기간인 {minimum_date:%Y/%m/%d}부터 "
            f"{maximum_date:%Y/%m/%d} 사이의 날짜를 입력해 주세요."
        )


def read_integer(prompt: str, minimum: int, maximum: int) -> int:
    while True:
        value = input(prompt).strip()
        try:
            parsed = int(value)
        except ValueError:
            print("정수로 입력해 주세요.")
            continue
        if minimum <= parsed <= maximum:
            return parsed
        print(f"{minimum}부터 {maximum} 사이의 값을 입력해 주세요.")


def load_resources():
    missing_files = [
        filename
        for filename in ARTIFACT_FILES
        if not (MODEL_DIR / filename).is_file()
    ]
    available_models = [
        name
        for name in MODEL_PRIORITY
        if (MODEL_DIR / f"{name}.pkl").is_file()
    ]
    if not available_models:
        missing_files.append("학습된 모델 파일 (*.pkl)")
    if missing_files:
        print("모델 파일을 찾을 수 없습니다:")
        for filename in missing_files:
            print(f"  - {filename}")
        print("프로젝트 루트에서 `python main.py`를 먼저 실행해 주세요.")
        return None

    model_name = available_models[0]
    artifact_preprocessing_enabled = joblib.load(
        MODEL_DIR / "preprocessing_enabled.pkl"
    )
    if not isinstance(artifact_preprocessing_enabled, bool):
        raise ValueError("preprocessing_enabled.pkl의 값이 올바르지 않습니다.")
    if artifact_preprocessing_enabled != PREPROCESSING_ENABLED:
        raise ValueError(
            "학습 시 전처리 설정과 현재 PREPROCESSING_ENABLED 값이 다릅니다. "
            "현재 설정으로 모델을 다시 학습해 주세요."
        )

    if PREPROCESSING_ENABLED and not (MODEL_DIR / "StandardScaler.pkl").is_file():
        print("모델 파일을 찾을 수 없습니다:")
        print("  - StandardScaler.pkl")
        print("프로젝트 루트에서 `python main.py`를 먼저 실행해 주세요.")
        return None

    model = joblib.load(MODEL_DIR / f"{model_name}.pkl")
    scaler = (
        joblib.load(MODEL_DIR / "StandardScaler.pkl")
        if PREPROCESSING_ENABLED
        else None
    )
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
    usage_thresholds = np.asarray(
        joblib.load(MODEL_DIR / "usage_thresholds.pkl"),
        dtype=np.float64,
    )

    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError("feature_names.pkl에 유효한 피처 목록이 없습니다.")
    if (
        usage_thresholds.shape != (2,)
        or not np.isfinite(usage_thresholds).all()
        or usage_thresholds[0] > usage_thresholds[1]
    ):
        raise ValueError("usage_thresholds.pkl의 사용량 기준이 올바르지 않습니다.")

    return model_name, model, scaler, feature_names, usage_thresholds


def main() -> int:
    print("서울 자전거 시간별 대여량 예측기")
    print("날짜와 시간을 입력하면 CSV에서 해당 시간의 기상 정보를 가져옵니다.\n")

    resources = load_resources()
    if resources is None:
        return 1
    model_name, model, scaler, feature_names, thresholds = resources

    dataframe = load_dataset()
    dates = parse_dates(dataframe[DATE_COLUMN])
    minimum_date = dates.min().date()
    maximum_date = dates.max().date()
    print(f"입력 가능 기간: {minimum_date:%Y/%m/%d} ~ {maximum_date:%Y/%m/%d}")
    selected_date = read_date(minimum_date, maximum_date)
    date_mask = dates.dt.date == selected_date
    selected_day = dataframe.loc[date_mask].copy()
    available_hours = sorted(
        pd.to_numeric(selected_day["Hour"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    if not available_hours:
        raise ValueError(f"{selected_date:%Y/%m/%d} has no hourly data in the CSV.")

    hour = read_integer(
        f"시간 ({available_hours[0]}-{available_hours[-1]}): ",
        available_hours[0],
        available_hours[-1],
    )
    hour_values = pd.to_numeric(selected_day["Hour"], errors="coerce")
    matching_rows = selected_day.loc[hour_values == hour]
    if matching_rows.empty:
        valid_hours = ", ".join(str(value) for value in available_hours)
        raise ValueError(f"해당 날짜의 시간별 데이터가 없습니다. 가능한 시간: {valid_hours}")
    if len(matching_rows) > 1:
        raise ValueError(f"{selected_date:%Y/%m/%d} {hour}시에 중복 데이터가 있습니다.")

    weather_row = matching_rows.iloc[0]
    season = str(weather_row["Seasons"])
    holiday = str(weather_row["Holiday"])
    values = {
        DATE_COLUMN: selected_date.strftime("%Y/%m/%d"),
        "Hour": hour,
        "Seasons": season,
        "Holiday": holiday,
    }
    weather_columns = (
        "Temperature(C)",
        "Humidity(%)",
        "Wind speed (m/s)",
        "Rainfall(mm)",
        "Snowfall(cm)",
    )
    for column in weather_columns:
        value = pd.to_numeric(weather_row[column], errors="coerce")
        if pd.isna(value) or not np.isfinite(value):
            raise ValueError(
                f"CSV의 {column} 값이 유효하지 않습니다 "
                f"({selected_date:%Y/%m/%d}, {hour}시)."
            )
        values[column] = float(value)

    input_dataframe = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    features, transformed_names = preprocess_features(
        input_dataframe,
        feature_names=feature_names,
    )
    if transformed_names != feature_names:
        raise ValueError("입력 피처 순서가 학습 피처 순서와 일치하지 않습니다.")

    model_features = scaler.transform(features) if scaler is not None else features
    prediction = float(predict_non_negative(model, model_features)[0])
    predicted_count = max(0, int(round(prediction)))
    if predicted_count < thresholds[0]:
        usage_level = "낮은 편"
    elif predicted_count < thresholds[1]:
        usage_level = "보통"
    else:
        usage_level = "높은 편"

    print("\n예측 결과")
    print(f"{values[DATE_COLUMN]} {values['Hour']:02d}시")
    print(f"자동 판정: {season}, {holiday}")
    print("기상 정보: CSV에서 해당 날짜·시간의 값을 불러왔습니다.")
    print(f"예상 대여량: {predicted_count}대")
    print(f"사용량 수준: {usage_level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())