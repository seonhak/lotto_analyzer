# 🎱 로또 당첨번호 분석 · 예측 프로그램

동행복권 공식 API로 전 회차 데이터를 수집하고, 통계 분석 및 3가지 예측 모델을 실행합니다.
Streamlit 대시보드로 인터랙티브하게 결과를 확인할 수 있습니다.

---

## 📁 파일 구조

```
lotto_analyzer/
├── main.py          ← CLI 통합 실행기 (여기서 시작!)
├── collector.py     ← 동행복권 API 데이터 수집
├── analyzer.py      ← 통계 분석 (빈도 / 패턴 / 히트맵)
├── predictor.py     ← 3가지 예측 모델
├── dashboard.py     ← Streamlit 대시보드
├── requirements.txt ← 필요 패키지
├── data/            ← 수집된 CSV 저장
└── charts/          ← 분석 차트 이미지 저장
```

---

## ⚙️ 설치

```bash
# 1. Python 3.10 이상 필요
python --version

# 2. 패키지 설치
pip install -r requirements.txt

# tensorflow는 선택사항 (LSTM 모델 사용 시)
pip install tensorflow
```

---

## 🚀 실행 방법

### 빠른 시작 (전체 실행)
```bash
# 데이터 수집 + 분석 + 예측 한 번에 (LSTM/GA 제외, 빠름)
python main.py --no-lstm --no-ga
```

### 단계별 실행
```bash
# 1. 데이터 수집만
python main.py --collect

# 2. 분석만
python main.py --analyze

# 3. 예측만 (가중확률 모델만)
python main.py --predict --no-lstm --no-ga

# 4. 예측 (모든 모델 포함, 수분 소요)
python main.py --predict
```

### Streamlit 대시보드 (추천)
```bash
python main.py --dashboard
# 또는
streamlit run dashboard.py
```
브라우저에서 http://localhost:8501 열기

### 기타 옵션
```bash
python main.py --force          # 전체 재수집
python main.py --sets 10        # 예측 조합 10개
python main.py --rounds 1100    # 1100회차까지만 수집
python main.py --help           # 도움말
```

---

## 📊 분석 내용

### 1단계 — 통계 분석
| 항목 | 내용 |
|------|------|
| 빈도 분석 | 번호별 출현 횟수, 핫/콜드 번호 구분 |
| 구간 분포 | 저(1~15)/중(16~30)/고(31~45) 구간별 분포 |
| 홀짝 분포 | 홀수/짝수 개수 비율 분포 |
| 합계 분포 | 6개 번호 합계의 분포 |
| 동반 출현 | 번호 쌍 동반 출현 빈도 히트맵 |
| Due 번호 | 오래 안 나온 번호 (미출현 간격) |

### 2단계 — 예측 모델
| 모델 | 특징 | 속도 |
|------|------|------|
| 가중 확률 | 최근 가중 빈도 + 미출현 보정 | ⚡ 빠름 |
| LSTM | tensorflow 딥러닝, 시계열 학습 | 🐢 수분 |
| GA + RF | 랜덤포레스트 + 유전 알고리즘 | 🐢 수분 |

---

## ⚠️ 주의사항

- 로또는 **완전 무작위 추첨**입니다
- 어떤 통계 모델도 실제 당첨 확률을 높이지 못합니다
- 이 프로그램은 **데이터 분석 · ML 학습 목적**입니다
- 동행복권 API에 과도한 요청을 보내지 않도록 딜레이(0.3초)가 적용됩니다
