"""
데이터 수집 단계: UCI Individual Household Electric Power Consumption 데이터셋을 내려받는다.
실제 서비스라면 이 부분이 검침기/센서로부터 실시간 수집 API 호출로 대체된다.
"""
import io
import zipfile
from pathlib import Path

import requests

DATA_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "household_power_consumption.txt"


def download_and_extract() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_FILE.exists():
        print(f"이미 다운로드됨: {RAW_FILE}")
        return RAW_FILE

    print(f"다운로드 중: {DATA_URL}")
    resp = requests.get(DATA_URL, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(DATA_DIR)

    print(f"완료: {RAW_FILE}")
    return RAW_FILE


if __name__ == "__main__":
    download_and_extract()
