"""
main.py — CLI 통합 실행기
사용법:
  python main.py             # 전체 실행 (수집 → 분석 → 예측)
  python main.py --collect   # 데이터 수집만
  python main.py --analyze   # 분석만 (데이터 필요)
  python main.py --predict   # 예측만 (데이터 필요)
  python main.py --no-lstm   # LSTM 제외
  python main.py --no-ga     # GA 제외
  python main.py --dashboard # 대시보드 실행
"""
import argparse
import os
import sys
import subprocess


def main():
    parser = argparse.ArgumentParser(description="로또 당첨번호 분석 · 예측 프로그램")
    parser.add_argument("--collect",   action="store_true", help="데이터 수집만 실행")
    parser.add_argument("--analyze",   action="store_true", help="통계 분석만 실행")
    parser.add_argument("--predict",   action="store_true", help="번호 예측만 실행")
    parser.add_argument("--dashboard", action="store_true", help="Streamlit 대시보드 실행")
    parser.add_argument("--force",     action="store_true", help="전체 재수집")
    parser.add_argument("--no-lstm",   action="store_true", help="LSTM 모델 제외")
    parser.add_argument("--no-ga",     action="store_true", help="GA+RF 모델 제외")
    parser.add_argument("--sets",      type=int, default=5, help="예측 조합 수 (기본 5)")
    parser.add_argument("--rounds",    type=int, default=None, help="수집 끝 회차 (기본 최신)")
    args = parser.parse_args()

    if args.dashboard:
        print("Streamlit 대시보드 실행 중...")
        dashboard_path = os.path.join(os.path.dirname(__file__), "dashboard.py")
        subprocess.run([sys.executable, "-m", "streamlit", "run", dashboard_path])
        return

    run_all = not (args.collect or args.analyze or args.predict)

    print("=" * 60)
    print("   🎱 로또 당첨번호 분석 · 예측 프로그램")
    print("=" * 60)

    # ── Step 1: 데이터 수집 ──
    if run_all or args.collect:
        print("\n[Step 1] 데이터 수집")
        from collector import collect_all
        df = collect_all(end=args.rounds, force=args.force)
    else:
        from collector import load_data
        df = load_data()

    if df is None or len(df) == 0:
        print("데이터가 없습니다. --collect 옵션으로 먼저 수집하세요.")
        return

    print(f"\n총 {len(df)}회차 데이터 사용")

    # ── Step 2: 통계 분석 ──
    if run_all or args.analyze:
        print("\n[Step 2] 통계 분석")
        from analyzer import run_all_analysis
        run_all_analysis(df)

    # ── Step 3: 번호 예측 ──
    if run_all or args.predict:
        print("\n[Step 3] 번호 예측")
        use_lstm = not args.no_lstm
        use_ga = not args.no_ga

        if use_lstm:
            print("  LSTM 사용 (시간이 소요됩니다. 제외하려면 --no-lstm)")
        if use_ga:
            print("  GA+RF 사용 (시간이 소요됩니다. 제외하려면 --no-ga)")

        from predictor import run_all_models
        results = run_all_models(df, use_lstm=use_lstm, use_ga=use_ga)

        print("\n" + "=" * 60)
        print("  최종 추천 번호 요약")
        print("=" * 60)

        for model_name, data in results.items():
            preds = data.get("predictions", [])
            if not preds:
                continue
            label = {"weighted": "가중 확률 모델", "lstm": "LSTM 딥러닝", "ga_rf": "GA + 랜덤포레스트"}[model_name]
            print(f"\n[{label}]")
            for i, combo in enumerate(preds[:args.sets], 1):
                print(f"  조합 {i}: {combo}  합={sum(combo)}")

    print("\n✅ 완료! 차트는 charts/ 폴더에 저장되었습니다.")
    print("   대시보드: python main.py --dashboard")


if __name__ == "__main__":
    main()
