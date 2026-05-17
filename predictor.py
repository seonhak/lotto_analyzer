"""
3단계: 예측 모델 모듈
- Model 1: 가중 확률 모델 (최근 N회 가중 빈도 + 미출현 보정)
- Model 2: LSTM 딥러닝 (45개 번호 이진 분류)
- Model 3: 유전 알고리즘 + 랜덤포레스트 앙상블
"""
import numpy as np
import pandas as pd
import random
import os
import warnings
import history
warnings.filterwarnings("ignore")

COLS = ["번호1", "번호2", "번호3", "번호4", "번호5", "번호6"]


# ──────────────────────────────────────────────
# Model 1: 가중 확률 모델
# ──────────────────────────────────────────────
class WeightedProbModel:
    """
    최근 N회 데이터에 지수 감쇠 가중치를 적용한 출현 빈도 계산.
    미출현 기간(due gap) 보정으로 오래 안 나온 번호에 추가 점수.
    """
    def __init__(self, recent_n: int = 200, due_weight: float = 0.3, decay: float = 0.995):
        self.recent_n = recent_n
        self.due_weight = due_weight
        self.decay = decay

    def fit(self, df: pd.DataFrame):
        self.df = df.sort_values("회차").reset_index(drop=True)
        return self

    def _compute_weights(self) -> np.ndarray:
        df = self.df.tail(self.recent_n).reset_index(drop=True)
        n = len(df)
        scores = np.zeros(46)  # index 1~45

        for i, (_, row) in enumerate(df.iterrows()):
            w = self.decay ** (n - 1 - i)  # 최근일수록 높은 가중치
            for col in COLS:
                scores[int(row[col])] += w

        # 미출현 간격 보정
        latest = int(self.df["회차"].max())
        for num in range(1, 46):
            appeared = self.df[self.df[COLS].isin([num]).any(axis=1)]["회차"].tolist()
            gap = latest - max(appeared) if appeared else latest
            scores[num] += gap * self.due_weight

        return scores[1:]  # index 0~44 (번호 1~45)

    def predict(self, n_sets: int = 5) -> list[list[int]]:
        scores = self._compute_weights()
        prob = scores / scores.sum()
        results = []
        for _ in range(n_sets * 10):
            nums = sorted(np.random.choice(range(1, 46), size=6, replace=False, p=prob).tolist())
            if nums not in results:
                results.append(nums)
            if len(results) >= n_sets:
                break
        return results[:n_sets]

    def top_numbers(self, k: int = 10) -> list[int]:
        scores = self._compute_weights()
        return (np.argsort(scores)[::-1][:k] + 1).tolist()


# ──────────────────────────────────────────────
# Model 2: LSTM 딥러닝
# ──────────────────────────────────────────────
class LSTMModel:
    """
    과거 window_size 회차의 번호를 45차원 이진 벡터로 인코딩 후
    LSTM으로 다음 회차 각 번호의 출현 확률 예측.
    """
    def __init__(self, window_size: int = 30, epochs: int = 30, batch_size: int = 32):
        self.window_size = window_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None

    def _encode(self, nums: list[int]) -> np.ndarray:
        vec = np.zeros(45)
        for n in nums:
            vec[n - 1] = 1
        return vec

    def _prepare_data(self, df: pd.DataFrame):
        df = df.sort_values("회차").reset_index(drop=True)
        sequences = []
        for _, row in df.iterrows():
            sequences.append(self._encode([int(row[c]) for c in COLS]))

        X, y = [], []
        for i in range(len(sequences) - self.window_size):
            X.append(sequences[i:i + self.window_size])
            y.append(sequences[i + self.window_size])
        return np.array(X), np.array(y)

    def fit(self, df: pd.DataFrame):
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
        except ImportError:
            print("  tensorflow가 없습니다. pip install tensorflow 후 재시도하세요.")
            return self

        X, y = self._prepare_data(df)
        print(f"  학습 데이터: {X.shape[0]}개 시퀀스 (윈도우={self.window_size})")

        self.model = Sequential([
            LSTM(128, input_shape=(self.window_size, 45), return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dropout(0.2),
            Dense(45, activation="sigmoid"),
        ])
        self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size, verbose=0,
                       validation_split=0.1)

        self._last_X = X[-1:]
        return self

    def predict(self, n_sets: int = 5) -> list[list[int]]:
        if self.model is None:
            print("  LSTM 모델 미학습 상태.")
            return []
        prob = self.model.predict(self._last_X, verbose=0)[0]
        results = []
        for _ in range(n_sets * 10):
            nums = sorted(np.random.choice(range(1, 46), size=6, replace=False,
                                           p=prob / prob.sum()).tolist())
            if nums not in results:
                results.append(nums)
            if len(results) >= n_sets:
                break
        return results[:n_sets]

    def top_numbers(self, k: int = 10) -> list[int]:
        if self.model is None:
            return []
        prob = self.model.predict(self._last_X, verbose=0)[0]
        return (np.argsort(prob)[::-1][:k] + 1).tolist()


# ──────────────────────────────────────────────
# Model 3: 유전 알고리즘 + 랜덤포레스트
# ──────────────────────────────────────────────
class GARandomForestModel:
    """
    랜덤포레스트로 각 번호의 출현 확률 추정 후,
    유전 알고리즘으로 통계적 특성(홀짝/합계/구간)을 만족하는 최적 조합 탐색.
    """
    def __init__(self, n_estimators: int = 100, ga_generations: int = 100,
                 ga_pop_size: int = 200, window_size: int = 10):
        self.n_estimators = n_estimators
        self.ga_generations = ga_generations
        self.ga_pop_size = ga_pop_size
        self.window_size = window_size
        self.rf_models = {}
        self.rf_probs = np.ones(45) / 45

    def _make_features(self, df: pd.DataFrame) -> tuple:
        df = df.sort_values("회차").reset_index(drop=True)
        all_X, all_y = {n: [] for n in range(1, 46)}, {n: [] for n in range(1, 46)}

        for i in range(self.window_size, len(df)):
            past = df.iloc[i - self.window_size:i]
            current = df.iloc[i]
            appeared = set(int(current[c]) for c in COLS)

            # 피처: 각 번호의 최근 window 출현 빈도 + 미출현 간격
            freq_feat = np.zeros(45)
            last_seen = np.zeros(45)
            for j, (_, row) in enumerate(past.iterrows()):
                for c in COLS:
                    n = int(row[c])
                    freq_feat[n - 1] += 1
                    last_seen[n - 1] = j + 1

            feat = np.concatenate([freq_feat, last_seen])

            for n in range(1, 46):
                all_X[n].append(feat)
                all_y[n].append(1 if n in appeared else 0)

        return all_X, all_y

    def fit(self, df: pd.DataFrame):
        from sklearn.ensemble import RandomForestClassifier
        print("  랜덤포레스트 학습 중 (45개 번호)...")
        all_X, all_y = self._make_features(df)

        probs = np.zeros(45)
        for n in range(1, 46):
            X = np.array(all_X[n])
            y = np.array(all_y[n])
            if len(set(y)) < 2:
                probs[n - 1] = y.mean()
                continue
            clf = RandomForestClassifier(n_estimators=self.n_estimators, random_state=42, n_jobs=-1)
            clf.fit(X[:-1], y[:-1])
            probs[n - 1] = clf.predict_proba(X[-1:])[0][1]
            self.rf_models[n] = clf

        self.rf_probs = probs
        return self

    def _fitness(self, individual: list[int]) -> float:
        """적합도: RF 확률 합 + 통계적 특성 점수"""
        prob_score = sum(self.rf_probs[n - 1] for n in individual)

        # 합계: 100~175 범위 선호
        total = sum(individual)
        sum_score = 1.0 - abs(total - 138) / 138

        # 홀짝 균형: 2~4개 홀수 선호
        odd_cnt = sum(1 for n in individual if n % 2 == 1)
        odd_score = 1.0 - abs(odd_cnt - 3) / 3

        # 구간 균형: 저/중/고 각 2개 선호
        low = sum(1 for n in individual if n <= 15)
        mid = sum(1 for n in individual if 16 <= n <= 30)
        high = sum(1 for n in individual if n >= 31)
        range_score = 1.0 - (abs(low - 2) + abs(mid - 2) + abs(high - 2)) / 6

        return prob_score * 0.5 + sum_score * 0.2 + odd_score * 0.15 + range_score * 0.15

    def _ga_evolve(self, n_sets: int) -> list[list[int]]:
        population = [sorted(random.sample(range(1, 46), 6)) for _ in range(self.ga_pop_size)]

        for gen in range(self.ga_generations):
            scored = sorted(population, key=self._fitness, reverse=True)
            elite = scored[:self.ga_pop_size // 5]
            next_gen = elite[:]

            while len(next_gen) < self.ga_pop_size:
                p1, p2 = random.choices(elite, k=2)
                child = sorted(set(p1[:3] + p2[3:]))
                if len(child) < 6:
                    extra = random.choices([n for n in range(1, 46) if n not in child], k=6 - len(child))
                    child = sorted(child + extra)
                # 돌연변이 (10%)
                if random.random() < 0.1:
                    idx = random.randint(0, 5)
                    child[idx] = random.choice([n for n in range(1, 46) if n not in child])
                    child.sort()
                next_gen.append(child[:6])

            population = next_gen

        final = sorted(population, key=self._fitness, reverse=True)
        results = []
        for ind in final:
            if ind not in results:
                results.append(ind)
            if len(results) >= n_sets:
                break
        return results

    def predict(self, n_sets: int = 5) -> list[list[int]]:
        print("  유전 알고리즘 최적화 중...")
        return self._ga_evolve(n_sets)

    def top_numbers(self, k: int = 10) -> list[int]:
        return (np.argsort(self.rf_probs)[::-1][:k] + 1).tolist()


# ──────────────────────────────────────────────
# 백테스트
# ──────────────────────────────────────────────
def backtest(df: pd.DataFrame, model, test_rounds: int = 50, window: int = 500) -> dict:
    """
    마지막 test_rounds 회차를 테스트셋으로 사용.
    각 회차에서 학습 후 예측 → 실제 번호와 매칭 개수 측정.
    """
    df = df.sort_values("회차").reset_index(drop=True)
    total = len(df)
    results = []

    print(f"  백테스트: 최근 {test_rounds}회차 검증 중...")
    for i in range(total - test_rounds, total):
        train = df.iloc[max(0, i - window):i]
        actual = set(int(df.iloc[i][c]) for c in COLS)

        try:
            model.fit(train)
            preds = model.predict(n_sets=1)
            if preds:
                matched = len(set(preds[0]) & actual)
            else:
                matched = 0
        except Exception:
            matched = 0

        results.append(matched)

    avg = np.mean(results)
    dist = Counter(results)
    print(f"  평균 매칭: {avg:.2f}개 / 6개")
    return {"avg_match": avg, "distribution": dict(dist), "results": results}


from collections import Counter


def run_all_models(df: pd.DataFrame, use_lstm: bool = True, use_ga: bool = True) -> dict:
    output = {}

    print("\n" + "=" * 50)
    print("[Model 1] 가중 확률 모델")
    print("=" * 50)
    m1 = WeightedProbModel(recent_n=200, due_weight=0.3)
    m1.fit(df)
    pred1 = m1.predict(n_sets=5)
    top1 = m1.top_numbers(10)
    history.save("가중확률모델", pred1, top1)
    output["weighted"] = {"predictions": pred1, "top_numbers": top1}
    print("예측 번호 조합:")
    for i, combo in enumerate(pred1, 1):
        print(f"  조합 {i}: {combo}")
    print(f"추천 번호 Top 10: {top1}")

    if use_lstm:
        print("\n" + "=" * 50)
        print("[Model 2] LSTM 딥러닝")
        print("=" * 50)
        m2 = LSTMModel(window_size=30, epochs=30)
        m2.fit(df)
        pred2 = m2.predict(n_sets=5)
        top2 = m2.top_numbers(10)
        history.save("LSTM딥러닝", pred2, top2)
        output["lstm"] = {"predictions": pred2, "top_numbers": top2}
        print("예측 번호 조합:")
        for i, combo in enumerate(pred2, 1):
            print(f"  조합 {i}: {combo}")
        print(f"추천 번호 Top 10: {top2}")
    else:
        output["lstm"] = {"predictions": [], "top_numbers": []}

    if use_ga:
        print("\n" + "=" * 50)
        print("[Model 3] GA + 랜덤포레스트")
        print("=" * 50)
        m3 = GARandomForestModel(n_estimators=50, ga_generations=50, ga_pop_size=100)
        m3.fit(df)
        pred3 = m3.predict(n_sets=5)
        top3 = m3.top_numbers(10)
        history.save("GA+랜덤포레스트", pred3, top3)
        output["ga_rf"] = {"predictions": pred3, "top_numbers": top3}
        print("예측 번호 조합:")
        for i, combo in enumerate(pred3, 1):
            print(f"  조합 {i}: {combo}")
        print(f"추천 번호 Top 10: {top3}")
    else:
        output["ga_rf"] = {"predictions": [], "top_numbers": []}

    return output


if __name__ == "__main__":
    from collector import load_data
    df = load_data()
    run_all_models(df, use_lstm=True, use_ga=True)
