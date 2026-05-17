# history.py
"""
예측 이력 저장/로드 모듈
저장 위치: data/prediction_history.json
"""
import json
import os
from datetime import datetime

HISTORY_PATH = os.path.join(os.path.dirname(__file__), "data", "prediction_history.json")


def save(model_name: str, predictions: list[list[int]], top_numbers: list[int], memo: str = ""):
    """예측 결과 1건을 이력 파일에 append"""
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

    record = {
        "id": _next_id(),
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "predictions": predictions,       # [[1,5,12,23,34,41], ...]
        "top_numbers": top_numbers,       # [7, 23, 41, ...]
        "memo": memo,
    }

    history = load_all()
    history.append(record)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    return record


def load_all() -> list[dict]:
    """전체 이력 반환 (없으면 빈 리스트)"""
    if not os.path.exists(HISTORY_PATH):
        return []
    with open(HISTORY_PATH, encoding="utf-8") as f:
        return json.load(f)


def delete(record_id: int):
    """특정 id 이력 삭제"""
    history = [r for r in load_all() if r["id"] != record_id]
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def _next_id() -> int:
    history = load_all()
    return max((r["id"] for r in history), default=0) + 1