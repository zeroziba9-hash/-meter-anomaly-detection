"""
검침 이상탐지 서빙 API.

배치 스크립트(src/detect_anomalies.py)로 학습·검증한 로직을
실시간 요청 하나당 판정하는 형태로 감싼 것. 실제 서비스라면 검침기 게이트웨이가
이 엔드포인트를 주기적으로 호출해 이상 여부를 받아가는 구조가 된다.

주의: "무활동 12시간 지속" 같은 스트릭(streak) 판정은 여러 시점의 상태를 필요로 하므로
이 API는 단일 시점에 대해 "지금 이 시간대가 저사용 구간인지"만 반환한다.
스트릭 자체는 호출 측(혹은 별도 상태저장 서비스)에서 누적 판단한다.
"""
import json
import pickle
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

_model = None
_hour_dow_stats = None
_meta = None


def _load_artifacts() -> None:
    global _model, _hour_dow_stats, _meta
    if _model is not None:
        return
    with open(MODEL_DIR / "model.pkl", "rb") as f:
        _model = pickle.load(f)
    _hour_dow_stats = pd.read_csv(MODEL_DIR / "hour_dow_stats.csv")
    with open(MODEL_DIR / "meta.json", encoding="utf-8") as f:
        _meta = json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="검침 이상탐지 API",
    description="가정용 전력 검침값을 받아 이상 사용 패턴/저사용 여부를 판정합니다.",
    version="1.0.0",
    lifespan=lifespan,
)


class MeterReading(BaseModel):
    timestamp: datetime = Field(..., description="검침 시각 (ISO 8601)")
    global_active_power: float = Field(..., description="해당 시간대 평균 유효전력(kW)")
    rolling_mean_24h: float = Field(..., description="직전 24시간 평균 사용량(kW)")
    rolling_std_24h: float = Field(..., gt=0, description="직전 24시간 사용량 표준편차(kW)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "timestamp": "2024-01-15T21:00:00",
                "global_active_power": 4.8,
                "rolling_mean_24h": 1.6,
                "rolling_std_24h": 0.7,
            }
        }
    )


class AnomalyResult(BaseModel):
    is_pattern_anomaly: bool
    is_low_usage: bool
    anomaly_score: float
    zscore_24h: float
    zscore_pattern: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=AnomalyResult)
def predict(reading: MeterReading) -> AnomalyResult:
    _load_artifacts()

    ts = reading.timestamp
    hour, dayofweek = ts.hour, ts.weekday()

    zscore_24h = (reading.global_active_power - reading.rolling_mean_24h) / reading.rolling_std_24h

    row = _hour_dow_stats[
        (_hour_dow_stats["dayofweek"] == dayofweek) & (_hour_dow_stats["hour"] == hour)
    ]
    if not row.empty and row["std"].iloc[0] > 0:
        pattern_mean = row["mean"].iloc[0]
        pattern_std = row["std"].iloc[0]
        zscore_pattern = (reading.global_active_power - pattern_mean) / pattern_std
    else:
        zscore_pattern = 0.0

    features = pd.DataFrame(
        [[reading.global_active_power, zscore_24h, zscore_pattern, hour, dayofweek]],
        columns=_meta["features"],
    )
    is_anomaly = _model.predict(features)[0] == -1
    score = float(-_model.score_samples(features)[0])
    is_low_usage = reading.global_active_power <= _meta["low_usage_threshold"]

    return AnomalyResult(
        is_pattern_anomaly=bool(is_anomaly),
        is_low_usage=bool(is_low_usage),
        anomaly_score=score,
        zscore_24h=float(zscore_24h),
        zscore_pattern=float(zscore_pattern),
    )
