"""
2단계: 통계 분석 모듈
- 번호별 빈도 분석 (핫/콜드 번호)
- 구간 / 홀짝 / 합계 분포
- 번호 쌍 동반 출현 히트맵
- 미출현 간격 (due 번호)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from itertools import combinations
from collections import Counter
import os

# 한글 폰트 설정 (macOS/Windows/Linux 자동 탐지)
def set_korean_font():
    candidates = [
        "AppleGothic", "NanumGothic", "NanumBarunGothic",
        "Malgun Gothic", "Noto Sans KR", "DejaVu Sans"
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False

set_korean_font()

BALL_COLORS = {
    (1, 10): "#FBC400",
    (11, 20): "#69C8F2",
    (21, 30): "#FF7272",
    (31, 40): "#AAAAAA",
    (41, 45): "#B0D840",
}

CHARTS_DIR = os.path.join(os.path.dirname(__file__), "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


def get_ball_color(n: int) -> str:
    for (lo, hi), color in BALL_COLORS.items():
        if lo <= n <= hi:
            return color
    return "#CCCCCC"


def extract_numbers(df: pd.DataFrame) -> pd.Series:
    """모든 당첨번호를 flat series로 반환 (보너스 제외)"""
    cols = ["번호1", "번호2", "번호3", "번호4", "번호5", "번호6"]
    return df[cols].values.flatten()


def frequency_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """번호별 출현 빈도 분석"""
    all_nums = extract_numbers(df)
    total_rounds = len(df)
    freq = Counter(all_nums)
    result = []
    for n in range(1, 46):
        cnt = freq.get(n, 0)
        result.append({
            "번호": n,
            "출현횟수": cnt,
            "출현율(%)": round(cnt / total_rounds * 100, 2),
            "색상구간": next(f"{lo}~{hi}" for (lo, hi) in BALL_COLORS if lo <= n <= hi),
        })
    df_freq = pd.DataFrame(result).set_index("번호")
    hot_threshold = df_freq["출현횟수"].quantile(0.7)
    cold_threshold = df_freq["출현횟수"].quantile(0.3)
    df_freq["구분"] = df_freq["출현횟수"].apply(
        lambda x: "🔥 핫" if x >= hot_threshold else ("🧊 콜드" if x <= cold_threshold else "보통")
    )
    return df_freq


def plot_frequency(df_freq: pd.DataFrame, save: bool = True):
    fig, ax = plt.subplots(figsize=(16, 5))
    nums = df_freq.index.tolist()
    counts = df_freq["출현횟수"].tolist()
    colors = [get_ball_color(n) for n in nums]
    bars = ax.bar(nums, counts, color=colors, edgecolor="white", linewidth=0.5)
    mean_val = np.mean(counts)
    ax.axhline(mean_val, color="#E24B4A", linestyle="--", linewidth=1.2, label=f"평균 {mean_val:.1f}회")
    ax.set_xlabel("번호", fontsize=11)
    ax.set_ylabel("출현 횟수", fontsize=11)
    ax.set_title("번호별 출현 빈도 (1~45)", fontsize=13, fontweight="bold")
    ax.set_xticks(range(1, 46))
    ax.tick_params(axis="x", labelsize=7)
    ax.legend()
    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "01_frequency.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"저장: {path}")
    plt.show()
    plt.close()


def range_analysis(df: pd.DataFrame) -> dict:
    """구간 / 홀짝 / 합계 분포 분석"""
    cols = ["번호1", "번호2", "번호3", "번호4", "번호5", "번호6"]
    nums_matrix = df[cols].values

    # 구간 분포 (행별)
    def count_range(row):
        low = sum(1 for n in row if 1 <= n <= 15)
        mid = sum(1 for n in row if 16 <= n <= 30)
        high = sum(1 for n in row if 31 <= n <= 45)
        return low, mid, high

    ranges = [count_range(row) for row in nums_matrix]
    range_df = pd.DataFrame(ranges, columns=["저(1~15)", "중(16~30)", "고(31~45)"])

    # 홀짝
    odd_counts = [sum(1 for n in row if n % 2 == 1) for row in nums_matrix]
    even_counts = [6 - o for o in odd_counts]

    # 합계
    sums = [sum(row) for row in nums_matrix]

    return {
        "range_df": range_df,
        "odd_counts": odd_counts,
        "sums": sums,
    }


def plot_range_analysis(result: dict, save: bool = True):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 구간 분포 평균
    ax = axes[0]
    range_mean = result["range_df"].mean()
    ax.bar(range_mean.index, range_mean.values, color=["#69C8F2", "#FBC400", "#FF7272"], edgecolor="white")
    ax.set_title("평균 구간 분포", fontsize=12, fontweight="bold")
    ax.set_ylabel("평균 개수")

    # 홀수 개수 분포
    ax = axes[1]
    odd_counter = Counter(result["odd_counts"])
    xs = sorted(odd_counter.keys())
    ax.bar(xs, [odd_counter[x] for x in xs], color="#B0D840", edgecolor="white")
    ax.set_title("홀수 개수 분포", fontsize=12, fontweight="bold")
    ax.set_xlabel("홀수 개수")
    ax.set_ylabel("회차 수")
    ax.set_xticks(xs)

    # 합계 분포
    ax = axes[2]
    ax.hist(result["sums"], bins=30, color="#7F77DD", edgecolor="white")
    ax.axvline(np.mean(result["sums"]), color="#E24B4A", linestyle="--", linewidth=1.5,
               label=f"평균 {np.mean(result['sums']):.1f}")
    ax.set_title("6개 번호 합계 분포", fontsize=12, fontweight="bold")
    ax.set_xlabel("합계")
    ax.set_ylabel("회차 수")
    ax.legend()

    plt.suptitle("구간 · 홀짝 · 합계 분포 분석", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "02_distribution.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"저장: {path}")
    plt.show()
    plt.close()


def cooccurrence_analysis(df: pd.DataFrame) -> np.ndarray:
    """번호 쌍 동반 출현 행렬 (45x45)"""
    cols = ["번호1", "번호2", "번호3", "번호4", "번호5", "번호6"]
    matrix = np.zeros((45, 45), dtype=int)
    for _, row in df[cols].iterrows():
        nums = sorted(row.tolist())
        for a, b in combinations(nums, 2):
            matrix[a - 1][b - 1] += 1
            matrix[b - 1][a - 1] += 1
    return matrix


def plot_cooccurrence(matrix: np.ndarray, save: bool = True):
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.eye(45, dtype=bool)
    sns.heatmap(
        matrix, ax=ax, cmap="YlOrRd", mask=mask,
        xticklabels=range(1, 46), yticklabels=range(1, 46),
        linewidths=0, cbar_kws={"label": "동반 출현 횟수"}
    )
    ax.set_title("번호 쌍 동반 출현 빈도 히트맵", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=7)
    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "03_cooccurrence.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"저장: {path}")
    plt.show()
    plt.close()


def due_number_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """미출현 간격(due 번호) — 마지막으로 나온 이후 몇 회 지났는지"""
    cols = ["번호1", "번호2", "번호3", "번호4", "번호5", "번호6"]
    latest_round = int(df["회차"].max())
    result = []
    for n in range(1, 46):
        appeared = df[df[cols].isin([n]).any(axis=1)]["회차"].tolist()
        if appeared:
            last = max(appeared)
            gap = latest_round - last
        else:
            gap = latest_round
        result.append({"번호": n, "마지막출현회차": last if appeared else 0, "미출현간격": gap})
    return pd.DataFrame(result).set_index("번호").sort_values("미출현간격", ascending=False)


def plot_due_numbers(due_df: pd.DataFrame, save: bool = True):
    fig, ax = plt.subplots(figsize=(14, 5))
    nums = due_df.index.tolist()
    gaps = due_df["미출현간격"].tolist()
    colors = [get_ball_color(n) for n in nums]
    ax.bar(range(len(nums)), gaps, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(nums)))
    ax.set_xticklabels([str(n) for n in nums], fontsize=8)
    ax.set_xlabel("번호")
    ax.set_ylabel("미출현 간격 (회차)")
    ax.set_title("번호별 미출현 간격 (due 번호) — 길수록 오래 안 나온 번호", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "04_due_numbers.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"저장: {path}")
    plt.show()
    plt.close()


def run_all_analysis(df: pd.DataFrame) -> dict:
    print("\n[통계 분석] 빈도 분석...")
    freq_df = frequency_analysis(df)
    plot_frequency(freq_df)

    print("[통계 분석] 구간·홀짝·합계 분포...")
    range_result = range_analysis(df)
    plot_range_analysis(range_result)

    print("[통계 분석] 동반 출현 히트맵...")
    matrix = cooccurrence_analysis(df)
    plot_cooccurrence(matrix)

    print("[통계 분석] 미출현 간격 분석...")
    due_df = due_number_analysis(df)
    plot_due_numbers(due_df)

    print("\n[통계 요약]")
    print("--- 핫 번호 (상위 30%) ---")
    hot = freq_df[freq_df["구분"] == "🔥 핫"].sort_values("출현횟수", ascending=False)
    print(hot[["출현횟수", "출현율(%)"]].head(10).to_string())

    print("\n--- 콜드 번호 (하위 30%) ---")
    cold = freq_df[freq_df["구분"] == "🧊 콜드"].sort_values("출현횟수")
    print(cold[["출현횟수", "출현율(%)"]].head(10).to_string())

    print("\n--- Due 번호 Top 10 ---")
    print(due_df.head(10).to_string())

    return {
        "freq_df": freq_df,
        "range_result": range_result,
        "cooccurrence_matrix": matrix,
        "due_df": due_df,
    }


if __name__ == "__main__":
    from collector import load_data
    df = load_data()
    run_all_analysis(df)
