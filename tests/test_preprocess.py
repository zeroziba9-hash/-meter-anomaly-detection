import numpy as np
import pandas as pd

from preprocess import add_features, clean_and_resample


def _make_raw_minute_data(days: int = 5) -> pd.DataFrame:
    """실제 원본과 같은 형태(분단위, 결측치 포함)의 합성 데이터를 만든다."""
    idx = pd.date_range("2024-01-01", periods=days * 24 * 60, freq="min")
    rng = np.random.default_rng(42)

    # 낮에는 사용량이 높고 밤에는 낮은 하루 주기 패턴 + 노이즈
    hour_of_day = idx.hour + idx.minute / 60
    base = 1.0 + 1.5 * np.clip(np.sin((hour_of_day - 6) / 24 * 2 * np.pi), 0, None)
    noise = rng.normal(0, 0.1, size=len(idx))
    power = np.clip(base + noise, 0.05, None)

    df = pd.DataFrame(
        {
            "Global_active_power": power,
            "Global_reactive_power": power * 0.1,
            "Voltage": rng.normal(235, 2, size=len(idx)),
            "Global_intensity": power * 4,
            "Sub_metering_1": 0.0,
            "Sub_metering_2": 0.0,
            "Sub_metering_3": 0.0,
        },
        index=idx,
    )

    # 짧은 결측 구간 주입 (실제 검침기 통신 장애 시나리오)
    df.iloc[100:103] = np.nan
    return df


def test_clean_and_resample_produces_hourly_rows_without_gaps():
    raw = _make_raw_minute_data(days=3)
    hourly = clean_and_resample(raw)

    assert not hourly["Global_active_power"].isna().any()
    # 3일치 분단위 데이터를 시간별로 리샘플하면 대략 72개 행이어야 한다
    assert 70 <= len(hourly) <= 73
    # 리샘플 간격이 정확히 1시간인지 확인
    assert (hourly.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()


def test_add_features_creates_expected_columns_without_nan():
    raw = _make_raw_minute_data(days=5)
    hourly = clean_and_resample(raw)
    featured = add_features(hourly)

    expected_cols = {"hour", "dayofweek", "is_weekend", "zscore_24h", "zscore_pattern"}
    assert expected_cols.issubset(featured.columns)
    assert not featured[list(expected_cols)].isna().any().any()
    assert featured["hour"].between(0, 23).all()
    assert featured["is_weekend"].isin([0, 1]).all()
