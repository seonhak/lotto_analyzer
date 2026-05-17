"""
1단계: 동행복권 API로 전회차 데이터 수집
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry
def safe_read_csv(path: str) -> pd.DataFrame:

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp949",
        "euc-kr"
    ]

    last_error = None

    for enc in encodings:

        try:
            return pd.read_csv(
                path,
                encoding=enc
            )

        except Exception as e:
            last_error = e

    raise last_error

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "data",
    "lotto_all.csv"
)

BASE_URL = "https://www.dhlottery.co.kr/lt645/selectPstLt645InfoNew.do"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/136.0 Safari/537.36"
    ),
    "Referer": "https://www.dhlottery.co.kr/"
}


# -----------------------------
# Session 재사용 (속도 개선 핵심)
# -----------------------------
session = requests.Session()

retry_strategy = Retry(
    total=3,
    backoff_factor=0.5,
    status_forcelist=[429, 500, 502, 503, 504],
)

adapter = HTTPAdapter(
    pool_connections=10,
    pool_maxsize=10,
    max_retries=retry_strategy
)

session.mount("https://", adapter)
session.mount("http://", adapter)


def fetch_round(drw_no: int) -> dict | None:
    """
    특정 회차 데이터 조회
    """

    params = {
        "srchDir": "center",
        "srchLtEpsd": drw_no
    }

    try:
        res = session.get(
            BASE_URL,
            params=params,
            headers=HEADERS,
            timeout=5
        )

        res.raise_for_status()

        content_type = res.headers.get("Content-Type", "")

        if "application/json" not in content_type:
            print(f"{drw_no}회차 JSON 응답 아님")
            return None

        data = res.json()

        lotto_list = data.get("data", {}).get("list", [])

        if not lotto_list:
            print(f"{drw_no}회차 데이터 없음")
            return None

        lotto = lotto_list[0]

        return {
            "회차": lotto["ltEpsd"],
            "추첨일": lotto["ltRflYmd"],
            "번호1": lotto["tm1WnNo"],
            "번호2": lotto["tm2WnNo"],
            "번호3": lotto["tm3WnNo"],
            "번호4": lotto["tm4WnNo"],
            "번호5": lotto["tm5WnNo"],
            "번호6": lotto["tm6WnNo"],
            "보너스": lotto["bnsWnNo"],
            "1등당첨금": lotto["rnk1WnAmt"],
            "1등당첨수": lotto["rnk1WnNope"],
        }

    except Exception as e:
        print(f"{drw_no}회차 수집 오류: {e}")
        return None


def get_latest_round() -> int:
    """
    최신 회차 탐색
    """

    for drw_no in range(1300, 900, -1):
        data = fetch_round(drw_no)

        if data:
            return data["회차"]

        time.sleep(0.05)

    return 1150


def collect_all(
    start: int = 1,
    end: int = None,
    force: bool = False,
    max_workers: int = 5,
    request_delay: float = 0.05
) -> pd.DataFrame:
    """
    전체 회차 데이터 수집

    개선 사항:
    - Session 재사용
    - 병렬 요청
    - Retry 적용
    - 증분 수집
    """

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

    existing_df = None
    last_collected = 0

    # -----------------------------
    # 기존 데이터 확인
    # -----------------------------
    if os.path.exists(DATA_PATH) and not force:
        existing_df = safe_read_csv(DATA_PATH)

        if len(existing_df) > 0:
            last_collected = int(existing_df["회차"].max())

        print(f"기존 데이터 발견: {last_collected}회차까지 수집됨")

    # -----------------------------
    # 최신 회차 조회
    # -----------------------------
    if end is None:
        print("최신 회차 확인 중...")
        end = get_latest_round()
        print(f"최신 회차: {end}회")

    collect_start = (
        last_collected + 1
        if (existing_df is not None and not force)
        else start
    )

    if collect_start > end:
        print("이미 최신 데이터입니다.")
        return existing_df

    print(f"{collect_start}회 ~ {end}회 수집 시작...")

    results = []

    rounds = list(range(collect_start, end + 1))

    # -----------------------------
    # 병렬 수집
    # -----------------------------
    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {}

        for drw_no in rounds:
            future = executor.submit(fetch_round, drw_no)
            futures[future] = drw_no

            # 서버 부담 완화
            time.sleep(request_delay)

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="수집 중"
        ):
            data = future.result()

            if data:
                results.append(data)

    # 회차순 정렬
    results.sort(key=lambda x: x["회차"])

    new_df = pd.DataFrame(results)

    # -----------------------------
    # 기존 데이터와 병합
    # -----------------------------
    if existing_df is not None and len(new_df) > 0:

        df = pd.concat(
            [existing_df, new_df],
            ignore_index=True
        )

        df = df.drop_duplicates(
            subset=["회차"]
        ).sort_values("회차")

    elif len(new_df) > 0:
        df = new_df

    else:
        df = (
            existing_df
            if existing_df is not None
            else pd.DataFrame()
        )

    # -----------------------------
    # 저장
    # -----------------------------
    if len(df) > 0:

        df.to_csv(
            DATA_PATH,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"저장 완료: {DATA_PATH} "
            f"({len(df)}회차)"
        )

    return df


def load_data() -> pd.DataFrame:
    """
    저장된 CSV 로드
    """

    if not os.path.exists(DATA_PATH):
        print("데이터 파일 없음. 수집 시작")
        return collect_all()

    df = safe_read_csv(DATA_PATH)

    print(
        f"데이터 로드: {len(df)}회차 "
        f"({df['회차'].min()} ~ {df['회차'].max()}회)"
    )

    return df


if __name__ == "__main__":

    df = collect_all(
        max_workers=5,      # 동시 요청 수
        request_delay=0.05  # 요청 간 간격
    )

    print(df.tail())