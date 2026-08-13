# 검침 데이터 기반 이상탐지 (안부확인 시스템 프로토타입)

가정용 전력 검침 데이터를 수집·전처리하여, 평소와 다른 사용 패턴과 장기간 무활동 구간을
자동으로 탐지하는 파이프라인입니다. 스마트시티/IoT 플랫폼 기업에서 다루는
"검침정보·감지정보 기반 안부확인 시스템"과 동일한 문제 구조(정형/시계열 데이터 수집 →
전처리 → 이상탐지)를 공개 데이터로 재현한 포트폴리오 프로젝트입니다.

## 데이터

[UCI Machine Learning Repository - Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

- 프랑스 가정 1가구의 2006-12 ~ 2010-11, 1분 간격 전력 사용량 실측치
- 컬럼: 유효전력, 무효전력, 전압, 전류, 서브미터링(주방/세탁실/온수+에어컨) 등
- 실제 서비스 환경이라면 이 부분이 스마트 검침기(AMI)에서 실시간으로 들어오는
  API/MQTT 스트림으로 대체됩니다.

## 파이프라인

```
src/download_data.py    데이터 수집 (원본 zip 다운로드 및 해제)
src/preprocess.py       정제 + 시간별 리샘플링 + 피처 엔지니어링
src/detect_anomalies.py Isolation Forest + 규칙 기반 무활동 탐지, 시각화
src/train_model.py      API 서빙용 모델/통계 아티팩트 학습 및 저장
src/evaluate_detection.py 합성 이상치 주입을 통한 탐지율/오탐률 정량 검증
api/main.py              FastAPI 서빙 (POST /predict)
tests/                    pytest 단위테스트
Dockerfile                API 컨테이너 이미지
```

### 1. 수집 (`download_data.py`)
공개 데이터셋을 내려받아 `data/household_power_consumption.txt`로 저장합니다.

### 2. 전처리 (`preprocess.py`)
- 결측치(`?`)를 수치형으로 변환 후 시간 기반 보간 (짧은 통신 장애 가정)
- 분단위 → **시간단위** 리샘플링 (검침 주기와 유사하게)
- 파생 피처:
  - `zscore_24h`: 최근 24시간 이동평균 대비 편차
  - `zscore_pattern`: 같은 요일·같은 시간대 평균 대비 편차 (평소 생활 패턴과 비교)

### 3. 이상탐지 (`detect_anomalies.py`)
두 가지 방식을 함께 사용합니다.

- **Isolation Forest**: 사용량·편차 피처를 다변량으로 학습해 전반적으로 이례적인
  시간대를 탐지 (예: 평소 대비 과도한 전력 사용)
- **무활동 지속 탐지 (규칙 기반)**: 사용량이 하위 5% 수준으로 12시간 이상 이어지는
  구간을 "장기 부재 가능성"으로 플래그 — 안부확인 시스템의 핵심 시나리오

## 실행 방법

```bash
pip install -r requirements.txt
python src/download_data.py
python src/preprocess.py
python src/detect_anomalies.py
```

결과물:
- `data/hourly_power.csv` — 전처리된 시간별 데이터
- `data/anomaly_results.csv` — 이상탐지 결과 포함 전체 데이터
- `outputs/anomaly_overview.png` — 전체 기간 이상치 개요
- `outputs/anomaly_detail_month.png` — Isolation Forest 이상치 밀집 구간 확대
- `outputs/no_activity_detail.png` — 무활동 지속 구간 상세 (안부확인 시나리오)

## 시각화 결과

### 전체 기간 이상치 개요

전체 전력 사용량 시계열 위에 Isolation Forest가 탐지한 이상 시점을 표시합니다.

![전체 기간 전력 사용량 및 이상치 탐지 결과](outputs/anomaly_overview.png)

### 이상치 밀집 구간 상세

Isolation Forest 이상치가 밀집된 구간을 확대하여 평소 사용 패턴과의 차이를 보여줍니다.

![Isolation Forest 이상치 밀집 구간 상세](outputs/anomaly_detail_month.png)

### 장기 무활동 구간 상세

2008년 8월의 장기간 저사용 구간과 9월 1일 정상 패턴 복귀를 보여주는 안부확인 핵심 시나리오입니다.

![장기간 무활동 및 정상 패턴 복귀 구간](outputs/no_activity_detail.png)

## 주요 결과

- 전체 34,159개 시간대 중 Isolation Forest 이상치 684건(2.00%), 무활동 지속 이상치
  444건(1.30%) 탐지
- **2008년 8월 8일 ~ 8월 31일**: 전력 사용량이 평소 대비 최저 수준으로 3주 이상
  지속되다가 9월 1일 급격히 정상 패턴으로 복귀하는 구간을 자동 탐지함
  (`outputs/no_activity_detail.png`) — 실제 가구의 장기 부재(여름휴가 추정) 기간과
  일치하며, 검침 데이터만으로 "부재/무응답" 상황을 판별할 수 있음을 보여주는 사례

## 정량적 검증

지금까지의 결과(8월 무활동 구간 탐지)는 "말이 되는 사례를 하나 찾았다"는 정성적
근거였습니다. 여기에 숫자를 더하기 위해, 정답(라벨)을 아는 합성 이상치를 원본 데이터에
주입하고 실제 탐지율을 측정했습니다.

```bash
python src/evaluate_detection.py
```

**방법**: 깨끗한 데이터에 (1) 무작위 시간대의 사용량을 3~6배로 부풀린 "스파이크" 149건과
(2) 12~24시간 연속으로 사용량을 최저 수준으로 깔아뭉갠 "무활동" 구간 20개(총 376시간)를
주입한 뒤, 학습된 모델이 이를 얼마나 잡아내는지 확인했습니다.

| 항목 | 결과 |
|---|---|
| 무활동(장기 부재) 탐지율 | **100%** (376/376시간) |
| 스파이크(과사용) 탐지율 | 57.05% (85/149건) |
| 오탐률 (미주입 시간대 중 이상 판정 비율) | 3.30% |

- 무활동 탐지가 100%인 것은 이 회사의 핵심 사업(검침 기반 안부확인)과 가장 관련 깊은
  시나리오가 안정적으로 동작함을 보여줍니다.
- 스파이크 탐지율이 상대적으로 낮은 이유는 Isolation Forest의 `contamination=0.02`
  설정 때문입니다 — 전체 중 상위 2%만 이상치로 판정하도록 임계값을 보수적으로 잡아서,
  애매하게 높은 스파이크는 "평소에도 이 정도는 있었다"고 넘어가는 경우가 있습니다.
  `contamination`을 높이면 recall은 오르지만 오탐률도 같이 오르는 트레이드오프가 있습니다.
- 오탐률(3.30%)은 상한 추정치입니다. 미주입 시간대 중 이상으로 판정된 것들 중 일부는
  실제 데이터에 원래 존재하던 자연적인 고사용 시간대일 수 있어(진짜 이상 상황), 사람이
  라벨링한 정답이 없는 한 이 값은 "진짜 오탐"과 "모델이 맞게 잡은 자연 이상치"를 구분하지
  못합니다.

결과는 `outputs/evaluation_report.json`에 저장됩니다.

## 서빙 (API + Docker)

배치 분석에서 끝나지 않고, 검침값 하나를 받아 즉시 이상 여부를 판정하는
FastAPI 서비스로 감쌌습니다. 실제 서비스라면 검침기 게이트웨이가 주기적으로
이 엔드포인트를 호출해 이상 여부를 받아가는 구조를 가정합니다.

### 모델 학습/저장

```bash
python src/train_model.py
```
`models/` 아래에 `model.pkl`(학습된 Isolation Forest), `hour_dow_stats.csv`
(요일×시간대별 평소 사용량 통계), `meta.json`(무활동 판정 임계값 등)이 저장됩니다.

### API 실행

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --reload
```

`POST /predict` 요청 예시:
```json
{
  "timestamp": "2024-01-15T21:00:00",
  "global_active_power": 4.8,
  "rolling_mean_24h": 1.6,
  "rolling_std_24h": 0.7
}
```
→ `is_pattern_anomaly`, `is_low_usage`, `anomaly_score` 등을 반환합니다.

> 스트릭(무활동 12시간 지속) 판정은 여러 시점의 상태를 필요로 하므로, 이 API는
> 단일 시점에 대해 "지금 이 시간대가 저사용 구간인지"만 반환합니다. 실제 연속
> 판정은 호출 측(또는 별도 상태 저장 서비스)에서 누적해서 처리하는 구조가 됩니다.

### Docker

```bash
docker build -t meter-anomaly-api .
docker run -p 8000:8000 meter-anomaly-api
```

### 테스트

```bash
pip install -r requirements-api.txt -r requirements-dev.txt
pytest
```
전처리 로직(합성 데이터 기반)과 API 엔드포인트에 대한 단위테스트가 포함되어 있습니다.

## 한계 및 확장 방향

- 단일 가구 데이터라 가구별 생활 패턴 편차를 반영한 개인화 임계값 튜닝이 필요
- 현재는 배치(일괄) 처리 + 요청 단위 API이며, 실서비스에서는 스트리밍
  파이프라인(Kafka 등)과 상태 저장 스트릭 판정, 실시간 알림 연동이 필요
- Isolation Forest 외 LSTM Autoencoder 등 시계열 특화 모델로 확장 가능
- 공공데이터포털 API 연동 시 국내 실측 데이터로 동일 파이프라인 재현 가능
