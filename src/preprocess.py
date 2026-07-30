"""
전처리 단계: 분단위 검침 원본 데이터를 정제하고 시간대별로 리샘플링한다.

원본 데이터: UCI Individual Household Electric Power Consumption
- 2006-12-16 ~ 2010-11-26, 1분 간격, 프랑스 가정 1가구
- 결측치는 '?' 문자열로 표기되어 있음

출력: data/hourly_power.csv (시간별 평균 전력 사용량 + 파생 피처)
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "household_power_consumption.txt"
OUT_FILE = DATA_DIR / "hourly_power.csv"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(
        RAW_FILE,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"])
    df = df.set_index("datetime").sort_index()

    numeric_cols = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def clean_and_resample(df: pd.DataFrame) -> pd.DataFrame:
    missing_ratio = df["Global_active_power"].isna().mean()
    print(f"결측치 비율: {missing_ratio:.4%}")

    # 짧은 결측 구간은 선형 보간(검침기 순간 통신 장애 등으로 가정), 나머지는 그대로 두고 리샘플 시 제외
    df = df.interpolate(method="time", limit=5)

    hourly = df.resample("h").mean()
    hourly = hourly.dropna(subset=["Global_active_power"])

    return hourly


def add_features(hourly: pd.DataFrame) -> pd.DataFrame:
    hourly = hourly.copy()
    hourly["hour"] = hourly.index.hour
    hourly["dayofweek"] = hourly.index.dayofweek
    hourly["is_weekend"] = hourly["dayofweek"].isin([5, 6]).astype(int)

    # 검침 이상탐지에 쓸 핵심 피처: 최근 24시간 대비 사용량 편차
    hourly["rolling_mean_24h"] = hourly["Global_active_power"].rolling(24, min_periods=12).mean()
    hourly["rolling_std_24h"] = hourly["Global_active_power"].rolling(24, min_periods=12).std()
    hourly["zscore_24h"] = (
        hourly["Global_active_power"] - hourly["rolling_mean_24h"]
    ) / hourly["rolling_std_24h"]

    # 같은 요일·시간대 대비 편차 (예: 매주 화요일 오전 9시 평소 패턴과 비교)
    hourly["hour_dow_mean"] = hourly.groupby(["dayofweek", "hour"])["Global_active_power"].transform("mean")
    hourly["hour_dow_std"] = hourly.groupby(["dayofweek", "hour"])["Global_active_power"].transform("std")
    hourly["zscore_pattern"] = (
        hourly["Global_active_power"] - hourly["hour_dow_mean"]
    ) / hourly["hour_dow_std"].replace(0, np.nan)

    hourly = hourly.dropna(subset=["zscore_24h", "zscore_pattern"])
    return hourly


def run() -> pd.DataFrame:
    df = load_raw()
    hourly = clean_and_resample(df)
    hourly = add_features(hourly)
    hourly.to_csv(OUT_FILE)
    print(f"전처리 완료: {OUT_FILE} ({len(hourly):,} rows)")
    return hourly


if __name__ == "__main__":
    run()
