"""
이상탐지 단계.

두 가지 방식을 함께 적용한다 (검침 기반 안부확인 시스템에서 흔히 쓰는 조합):

1) Isolation Forest — 다변량 패턴 기반 이상치 탐지 (전력 사용 패턴이 평소와 전반적으로 다른 시간대)
2) 규칙 기반 "무활동 지속" 탐지 — 평소라면 활동이 있어야 할 시간대에
   사용량이 장시간 최저 수준에 머무르는 경우를 감지 (독거 세대 안부확인 시나리오에 해당)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
IN_FILE = DATA_DIR / "hourly_power.csv"

FEATURES = ["Global_active_power", "zscore_24h", "zscore_pattern", "hour", "dayofweek"]

LOW_USAGE_THRESHOLD_QUANTILE = 0.05  # 하위 5% 사용량 = "거의 무활동"으로 간주
NO_ACTIVITY_HOURS = 12  # 이 시간 이상 무활동 지속되면 이상으로 플래그


def load_features() -> pd.DataFrame:
    df = pd.read_csv(IN_FILE, parse_dates=["datetime"], index_col="datetime")
    return df


def run_isolation_forest(df: pd.DataFrame) -> pd.DataFrame:
    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
    )
    X = df[FEATURES]
    df = df.copy()
    df["if_anomaly"] = model.fit_predict(X) == -1
    df["if_score"] = -model.score_samples(X)  # 클수록 이상치에 가까움
    return df


def detect_no_activity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    low_threshold = df["Global_active_power"].quantile(LOW_USAGE_THRESHOLD_QUANTILE)
    df["is_low_usage"] = df["Global_active_power"] <= low_threshold

    # 연속된 저사용 구간 길이 계산
    group_id = (df["is_low_usage"] != df["is_low_usage"].shift()).cumsum()
    streak_len = df.groupby(group_id)["is_low_usage"].transform("size")
    df["no_activity_anomaly"] = df["is_low_usage"] & (streak_len >= NO_ACTIVITY_HOURS)
    return df


def summarize(df: pd.DataFrame) -> None:
    n_if = df["if_anomaly"].sum()
    n_no_activity = df["no_activity_anomaly"].sum()
    print(f"전체 시간대: {len(df):,}")
    print(f"Isolation Forest 이상치: {n_if:,}건 ({n_if/len(df):.2%})")
    print(f"무활동 지속 이상치: {n_no_activity:,}건 ({n_no_activity/len(df):.2%})")

    print("\n[Isolation Forest 상위 이상치 TOP 10]")
    top = df.sort_values("if_score", ascending=False).head(10)
    print(top[["Global_active_power", "zscore_24h", "zscore_pattern", "if_score"]].to_string())

    no_activity_events = df[df["no_activity_anomaly"]]
    if not no_activity_events.empty:
        first_per_streak = no_activity_events.groupby(
            (no_activity_events.index.to_series().diff() > pd.Timedelta("1h")).cumsum()
        ).apply(lambda g: (g.index.min(), g.index.max()), include_groups=False)
        print(f"\n[무활동 지속 구간] 총 {len(first_per_streak)}개 구간")
        for start, end in list(first_per_streak)[:10]:
            print(f"  {start} ~ {end}")


def plot_results(df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df.index, df["Global_active_power"], linewidth=0.5, color="steelblue", label="전력 사용량 (kW)")

    anomalies = df[df["if_anomaly"]]
    ax.scatter(anomalies.index, anomalies["Global_active_power"], color="red", s=12, label="Isolation Forest 이상치", zorder=3)

    no_activity = df[df["no_activity_anomaly"]]
    ax.scatter(no_activity.index, no_activity["Global_active_power"], color="orange", s=12, label="무활동 지속 이상치", zorder=3)

    ax.set_title("가구별 시간당 전력 사용량 - 이상탐지 결과")
    ax.set_xlabel("시간")
    ax.set_ylabel("Global Active Power (kW)")
    ax.legend()
    fig.tight_layout()
    out_path = OUT_DIR / "anomaly_overview.png"
    fig.savefig(out_path, dpi=150)
    print(f"\n전체 기간 그래프 저장: {out_path}")
    plt.close(fig)

    # 이상치가 가장 밀집된 한 달 구간을 확대해서 별도 저장 (포트폴리오용 detail view)
    if not anomalies.empty:
        busiest_month = anomalies.index.to_period("M").value_counts().idxmax()
        month_df = df[df.index.to_period("M") == busiest_month]

        fig2, ax2 = plt.subplots(figsize=(16, 6))
        ax2.plot(month_df.index, month_df["Global_active_power"], linewidth=1, color="steelblue", label="전력 사용량 (kW)")
        m_anom = month_df[month_df["if_anomaly"]]
        m_no_act = month_df[month_df["no_activity_anomaly"]]
        ax2.scatter(m_anom.index, m_anom["Global_active_power"], color="red", s=25, label="Isolation Forest 이상치", zorder=3)
        ax2.scatter(m_no_act.index, m_no_act["Global_active_power"], color="orange", s=25, label="무활동 지속 이상치", zorder=3)
        ax2.set_title(f"{busiest_month} 상세 - 이상탐지 결과")
        ax2.set_xlabel("시간")
        ax2.set_ylabel("Global Active Power (kW)")
        ax2.legend()
        fig2.tight_layout()
        detail_path = OUT_DIR / "anomaly_detail_month.png"
        fig2.savefig(detail_path, dpi=150)
        print(f"상세 구간 그래프 저장: {detail_path}")
        plt.close(fig2)

    # 가장 긴 무활동 구간을 별도로 확대 (안부확인 시나리오의 핵심 근거 화면)
    if not no_activity.empty:
        longest_month = no_activity.index.to_period("M").value_counts().idxmax()
        window_start = pd.Timestamp(longest_month.start_time) - pd.Timedelta(days=3)
        window_end = pd.Timestamp(longest_month.end_time) + pd.Timedelta(days=3)
        window_df = df[window_start:window_end]

        fig3, ax3 = plt.subplots(figsize=(16, 6))
        ax3.plot(window_df.index, window_df["Global_active_power"], linewidth=1, color="steelblue", label="전력 사용량 (kW)")
        w_no_act = window_df[window_df["no_activity_anomaly"]]
        ax3.scatter(w_no_act.index, w_no_act["Global_active_power"], color="orange", s=25, label="무활동 지속 이상치", zorder=3)
        ax3.set_title(f"무활동 지속 구간 상세 ({longest_month}) — 안부확인 시나리오")
        ax3.set_xlabel("시간")
        ax3.set_ylabel("Global Active Power (kW)")
        ax3.legend()
        fig3.tight_layout()
        no_activity_path = OUT_DIR / "no_activity_detail.png"
        fig3.savefig(no_activity_path, dpi=150)
        print(f"무활동 구간 상세 그래프 저장: {no_activity_path}")
        plt.close(fig3)


def run() -> pd.DataFrame:
    df = load_features()
    df = run_isolation_forest(df)
    df = detect_no_activity(df)
    summarize(df)
    plot_results(df)

    out_csv = DATA_DIR / "anomaly_results.csv"
    df.to_csv(out_csv)
    print(f"\n결과 CSV 저장: {out_csv}")
    return df


if __name__ == "__main__":
    run()
