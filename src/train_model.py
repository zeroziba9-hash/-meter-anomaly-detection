"""
학습 단계: Isolation Forest를 학습시키고, API 서빙에 필요한 아티팩트를 저장한다.

저장 대상:
- model.pkl          학습된 IsolationForest
- hour_dow_stats.csv 요일x시간대별 평균/표준편차 (신규 검침값의 zscore_pattern 계산용)
- meta.json          무활동 판정 임계값 등 부가 정보
"""
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest

from preprocess import run as preprocess_run

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

FEATURES = ["Global_active_power", "zscore_24h", "zscore_pattern", "hour", "dayofweek"]
LOW_USAGE_THRESHOLD_QUANTILE = 0.05


def train() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    hourly_path = DATA_DIR / "hourly_power.csv"
    if hourly_path.exists():
        df = pd.read_csv(hourly_path, parse_dates=["datetime"], index_col="datetime")
    else:
        df = preprocess_run()

    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
    model.fit(df[FEATURES])

    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)

    # 신규 검침값의 zscore_pattern("평소 이 요일·시간대 대비 편차")을 계산하려면
    # 학습 데이터에서 뽑은 요일x시간대별 평균/표준편차가 필요하다.
    hour_dow_stats = (
        df.groupby(["dayofweek", "hour"])["Global_active_power"]
        .agg(["mean", "std"])
        .reset_index()
    )
    hour_dow_stats.to_csv(MODEL_DIR / "hour_dow_stats.csv", index=False)

    low_threshold = float(df["Global_active_power"].quantile(LOW_USAGE_THRESHOLD_QUANTILE))
    meta = {
        "low_usage_threshold": low_threshold,
        "features": FEATURES,
        "no_activity_hours_for_streak": 12,
    }
    with open(MODEL_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"모델 저장 완료: {MODEL_DIR}")
    print(f"저사용 임계값(무활동 판정 기준): {low_threshold:.4f} kW")


if __name__ == "__main__":
    train()
