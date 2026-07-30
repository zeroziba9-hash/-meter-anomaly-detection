"""
정량적 검증: 합성 이상치를 주입해서 실제 탐지율(recall)과 오탐률(FPR)을 측정한다.

방법:
1. 깨끗한 시간별 데이터에서 "평소 패턴"(요일x시간대별 평균/표준편차)을 기준선으로 저장
2. 원본 사용량에 두 종류의 합성 이상치를 무작위로 주입
   - spike: 특정 시간대 사용량을 3~6배로 부풀림 (평소보다 과도한 사용 시뮬레이션)
   - no_activity: 12~24시간 연속 구간을 최저 사용량 수준으로 깔아뭉갬 (장기 부재 시뮬레이션)
3. 주입된 데이터로 rolling 통계를 다시 계산하되, "평소 패턴" 기준선은 오염되지 않은
   원본 데이터에서 뽑은 값을 그대로 사용 (실제 서비스에서 모델이 학습해둔 기준과 같은 구조)
4. 학습된 모델(models/model.pkl)로 판정하고, 주입 위치와 비교해 recall/FPR 계산

주의: '오탐률(FPR)'은 주입하지 않은 시간대 중 이상으로 판정된 비율인데, 그 중에는
실제로 평소보다 사용량이 많았던 '진짜' 이상 시간대도 섞여 있을 수 있어 다소 과대추정된
수치다. 정확한 FPR을 보려면 사람이 라벨링한 실제 이상 여부가 필요하지만, 이 프로젝트는
공개 데이터라 라벨이 없으므로 이 한계를 보고서에 명시한다.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import add_features, clean_and_resample, load_raw

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

N_SPIKES = 150
N_STREAKS = 20
STREAK_MIN_HOURS = 12
STREAK_MAX_HOURS = 24
LOW_USAGE_FLOOR = 0.05  # 무활동 주입 시 사용할 값 범위 하한(kW)
LOW_USAGE_CEIL = 0.15
SPIKE_FACTOR_RANGE = (3.0, 6.0)
RANDOM_SEED = 7


def build_clean_baseline() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_raw()
    clean_hourly = clean_and_resample(raw)
    featured = add_features(clean_hourly)

    baseline_stats = (
        featured.groupby(["dayofweek", "hour"])["Global_active_power"]
        .agg(["mean", "std"])
        .reset_index()
    )
    return clean_hourly, baseline_stats


def inject_synthetic_anomalies(clean_hourly: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = clean_hourly.copy()
    df["label"] = "normal"

    n = len(df)

    # 1) 스파이크 주입 (개별 시간대)
    spike_positions = rng.choice(n, size=N_SPIKES, replace=False)
    factors = rng.uniform(*SPIKE_FACTOR_RANGE, size=N_SPIKES)
    for pos, factor in zip(spike_positions, factors):
        df.iloc[pos, df.columns.get_loc("Global_active_power")] *= factor
        df.iloc[pos, df.columns.get_loc("label")] = "injected_spike"

    # 2) 무활동 구간 주입 (연속 구간). 이미 낮은 구간과 겹치면 검증 의미가 약해지므로
    #    원본 사용량 중앙값보다 높은 지점 위주로 시작점을 고른다.
    median_power = clean_hourly["Global_active_power"].median()
    candidate_starts = np.where(clean_hourly["Global_active_power"].to_numpy() > median_power)[0]
    candidate_starts = candidate_starts[candidate_starts < n - STREAK_MAX_HOURS]
    starts = rng.choice(candidate_starts, size=N_STREAKS, replace=False)

    for start in starts:
        length = rng.integers(STREAK_MIN_HOURS, STREAK_MAX_HOURS + 1)
        end = start + length
        low_values = rng.uniform(LOW_USAGE_FLOOR, LOW_USAGE_CEIL, size=length)
        col = df.columns.get_loc("Global_active_power")
        label_col = df.columns.get_loc("label")
        df.iloc[start:end, col] = low_values
        df.iloc[start:end, label_col] = "injected_no_activity"

    return df


def recompute_features(df: pd.DataFrame, baseline_stats: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek

    df["rolling_mean_24h"] = df["Global_active_power"].rolling(24, min_periods=12).mean()
    df["rolling_std_24h"] = df["Global_active_power"].rolling(24, min_periods=12).std()
    df["zscore_24h"] = (df["Global_active_power"] - df["rolling_mean_24h"]) / df["rolling_std_24h"]

    index_name = df.index.name or "datetime"
    df = df.reset_index(names=index_name).merge(
        baseline_stats, on=["dayofweek", "hour"], how="left"
    ).set_index(index_name)
    df["zscore_pattern"] = (df["Global_active_power"] - df["mean"]) / df["std"].replace(0, np.nan)

    df = df.dropna(subset=["zscore_24h", "zscore_pattern"])
    return df


def apply_model(df: pd.DataFrame, meta: dict, model) -> pd.DataFrame:
    df = df.copy()
    X = df[meta["features"]]
    df["if_anomaly"] = model.predict(X) == -1

    low_threshold = meta["low_usage_threshold"]
    streak_hours = meta["no_activity_hours_for_streak"]
    df["is_low_usage"] = df["Global_active_power"] <= low_threshold
    group_id = (df["is_low_usage"] != df["is_low_usage"].shift()).cumsum()
    streak_len = df.groupby(group_id)["is_low_usage"].transform("size")
    df["no_activity_anomaly"] = df["is_low_usage"] & (streak_len >= streak_hours)

    df["flagged"] = df["if_anomaly"] | df["no_activity_anomaly"]
    return df


def report(df: pd.DataFrame) -> dict:
    results = {}

    for label, detector_col in [
        ("injected_spike", "if_anomaly"),
        ("injected_no_activity", "no_activity_anomaly"),
    ]:
        subset = df[df["label"] == label]
        if len(subset) == 0:
            continue
        recall = subset[detector_col].mean()
        results[label] = {
            "count": int(len(subset)),
            "recall": float(recall),
            "detector": detector_col,
        }

    normal = df[df["label"] == "normal"]
    fpr = normal["flagged"].mean()
    results["normal"] = {
        "count": int(len(normal)),
        "false_positive_rate": float(fpr),
    }

    print("=== 정량적 검증 결과 ===")
    for label, stats in results.items():
        if label == "normal":
            print(f"정상(미주입) 시간대: {stats['count']:,}건 중 {stats['false_positive_rate']:.2%} 이상 판정 (오탐률 상한 추정치)")
        else:
            print(f"{label}: {stats['count']}건 주입 → {stats['recall']:.2%} 탐지 ({stats['detector']} 기준)")

    return results


def run() -> dict:
    rng = np.random.default_rng(RANDOM_SEED)

    clean_hourly, baseline_stats = build_clean_baseline()

    with open(MODEL_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODEL_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    injected = inject_synthetic_anomalies(clean_hourly, rng)
    featured = recompute_features(injected, baseline_stats)
    scored = apply_model(featured, meta, model)

    results = report(scored)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "evaluation_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장: {out_path}")

    return results


if __name__ == "__main__":
    run()
