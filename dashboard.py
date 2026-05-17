"""
4단계: Streamlit 대시보드
실행: streamlit run dashboard.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import history
sys.path.insert(0, os.path.dirname(__file__))
from collector import load_data, collect_all, DATA_PATH
from analyzer import (
    frequency_analysis, range_analysis, cooccurrence_analysis, due_number_analysis
)
from predictor import WeightedProbModel, LSTMModel, GARandomForestModel

COLS = ["번호1", "번호2", "번호3", "번호4", "번호5", "번호6"]

BALL_COLOR_MAP = {
    **{n: "#FBC400" for n in range(1, 11)},
    **{n: "#69C8F2" for n in range(11, 21)},
    **{n: "#FF7272" for n in range(21, 31)},
    **{n: "#AAAAAA" for n in range(31, 41)},
    **{n: "#B0D840" for n in range(41, 46)},
}


def ball_html(num: int, size: int = 36, bonus: bool = False) -> str:
    bg = "#7B5EA7" if bonus else BALL_COLOR_MAP.get(num, "#ccc")
    return (
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:{size}px;height:{size}px;border-radius:50%;background:{bg};'
        f'color:white;font-weight:700;font-size:{size//2 - 1}px;margin:2px;">{num}</span>'
    )


st.set_page_config(
    page_title="로또 분석기",
    page_icon="🎱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.ball-row { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
.pred-card { background: #f8f9fa; border-radius: 12px; padding: 12px 16px; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)


# ── 사이드바 ──
with st.sidebar:
    st.title("🎱 로또 분석기")
    st.markdown("---")

    st.subheader("데이터 관리")
    if st.button("🔄 최신 데이터 업데이트", use_container_width=True):
        with st.spinner("최신 회차 수집 중..."):
            collect_all()
        st.success("업데이트 완료!")
        st.cache_data.clear()

    if st.button("📥 전체 재수집 (시간 소요)", use_container_width=True):
        with st.spinner("전체 수집 중... (수분 소요)"):
            collect_all(force=True)
        st.success("전체 수집 완료!")
        st.cache_data.clear()

    st.markdown("---")
    st.subheader("분석 설정")
    recent_n = st.slider("최근 N회차만 분석", 50, 1200, 300, 50)

    st.markdown("---")
    st.subheader("예측 모델 설정")
    use_weighted = st.checkbox("가중 확률 모델", value=True)
    use_lstm = st.checkbox("LSTM 딥러닝", value=False, help="tensorflow 필요, 수분 소요")
    use_ga = st.checkbox("GA + 랜덤포레스트", value=False, help="scikit-learn 필요, 수분 소요")
    n_sets = st.slider("예측 조합 수", 1, 10, 5)

    st.markdown("---")
    st.caption("데이터 출처: 동행복권 공식 API")


# ── 데이터 로드 ──
@st.cache_data
def get_data():
    if not os.path.exists(DATA_PATH):
        return collect_all()
    return load_data()

df_raw = get_data()
if df_raw is None or len(df_raw) == 0:
    st.error("데이터가 없습니다. 사이드바에서 데이터를 수집하세요.")
    st.stop()

df = df_raw.sort_values("회차").tail(recent_n).reset_index(drop=True)


# ── 탭 구성 ──
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["📊 개요", "🔥 빈도 분석", "📈 패턴 분석", "🤖 번호 예측", "🔬 백테스트", "📋 예측 이력"]
)

# ═══════════════════════════════════════
# TAB 1: 개요
# ═══════════════════════════════════════
with tab1:
    st.header("개요")
    latest = df_raw.sort_values("회차").iloc[-1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("전체 회차", f"{len(df_raw)}회")
    col2.metric("최신 회차", f"{int(latest['회차'])}회")
    col3.metric("분석 범위", f"최근 {recent_n}회")
    col4.metric("최신 추첨일", str(latest["추첨일"]))

    st.subheader("최신 당첨번호")
    nums = [int(latest[c]) for c in COLS]
    bonus = int(latest["보너스"])
    balls = "".join(ball_html(n) for n in nums)
    balls += '<span style="margin:0 8px;color:#666;font-size:20px;">+</span>'
    balls += ball_html(bonus, bonus=True)
    st.markdown(f'<div class="ball-row">{balls}</div>', unsafe_allow_html=True)
    st.caption(f"보너스번호: {bonus} (보라색)")

    st.subheader(f"최근 {min(20, recent_n)}회차 당첨번호")
    display_df = df.tail(20)[["회차", "추첨일"] + COLS + ["보너스", "1등당첨금", "1등당첨수"]].copy()
    display_df = display_df.sort_values("회차", ascending=False)
    display_df["1등당첨금"] = display_df["1등당첨금"].apply(lambda x: f"{int(x):,}원")
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════
# TAB 2: 빈도 분석
# ═══════════════════════════════════════
with tab2:
    st.header("빈도 분석")
    freq_df = frequency_analysis(df)

    # 막대 차트
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=freq_df.index.tolist(),
        y=freq_df["출현횟수"].tolist(),
        marker_color=[BALL_COLOR_MAP.get(n, "#ccc") for n in freq_df.index],
        text=freq_df["출현횟수"].tolist(),
        textposition="outside",
        textfont_size=9,
        name="출현횟수",
    ))
    mean_val = freq_df["출현횟수"].mean()
    fig.add_hline(y=mean_val, line_dash="dash", line_color="#E24B4A",
                  annotation_text=f"평균 {mean_val:.1f}회")
    fig.update_layout(
        title=f"번호별 출현 빈도 (최근 {recent_n}회 기준)",
        xaxis_title="번호", yaxis_title="출현 횟수",
        xaxis=dict(tickmode="linear", tick0=1, dtick=1),
        height=420, showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔥 핫 번호 Top 10")
        hot = freq_df[freq_df["구분"] == "🔥 핫"].sort_values("출현횟수", ascending=False).head(10)
        balls_html = "".join(ball_html(n) for n in hot.index.tolist())
        st.markdown(f'<div class="ball-row">{balls_html}</div>', unsafe_allow_html=True)
        st.dataframe(hot[["출현횟수", "출현율(%)"]], use_container_width=True)

    with col2:
        st.subheader("🧊 콜드 번호 Top 10")
        cold = freq_df[freq_df["구분"] == "🧊 콜드"].sort_values("출현횟수").head(10)
        balls_html = "".join(ball_html(n) for n in cold.index.tolist())
        st.markdown(f'<div class="ball-row">{balls_html}</div>', unsafe_allow_html=True)
        st.dataframe(cold[["출현횟수", "출현율(%)"]], use_container_width=True)


# ═══════════════════════════════════════
# TAB 3: 패턴 분석
# ═══════════════════════════════════════
with tab3:
    st.header("패턴 분석")

    # 구간/홀짝/합계
    range_result = range_analysis(df)
    col1, col2, col3 = st.columns(3)

    with col1:
        range_mean = range_result["range_df"].mean()
        fig = px.bar(x=range_mean.index, y=range_mean.values,
                     color=range_mean.index,
                     color_discrete_map={"저(1~15)": "#69C8F2", "중(16~30)": "#FBC400", "고(31~45)": "#FF7272"},
                     title="평균 구간 분포")
        fig.update_layout(showlegend=False, height=320, yaxis_title="평균 개수")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        from collections import Counter
        odd_c = Counter(range_result["odd_counts"])
        fig = px.bar(x=sorted(odd_c.keys()), y=[odd_c[k] for k in sorted(odd_c.keys())],
                     title="홀수 개수 분포", labels={"x": "홀수 개수", "y": "회차 수"},
                     color_discrete_sequence=["#B0D840"])
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        fig = px.histogram(x=range_result["sums"], nbins=30, title="6개 번호 합계 분포",
                           labels={"x": "합계", "y": "회차 수"},
                           color_discrete_sequence=["#7F77DD"])
        avg_sum = np.mean(range_result["sums"])
        fig.add_vline(x=avg_sum, line_dash="dash", line_color="#E24B4A",
                      annotation_text=f"평균 {avg_sum:.1f}")
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

    # 동반 출현 히트맵
    st.subheader("번호 쌍 동반 출현 히트맵")
    matrix = cooccurrence_analysis(df)
    fig = px.imshow(
        matrix, x=list(range(1, 46)), y=list(range(1, 46)),
        color_continuous_scale="YlOrRd", aspect="equal",
        labels={"color": "동반 출현 횟수"},
        title="번호 쌍 동반 출현 빈도",
    )
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)

    # Due 번호
    st.subheader("미출현 간격 (Due 번호) — 오래 안 나온 번호일수록 높음")
    due_df = due_number_analysis(df)
    due_sorted = due_df.sort_index()
    fig = go.Figure(go.Bar(
        x=due_sorted.index.tolist(),
        y=due_sorted["미출현간격"].tolist(),
        marker_color=[BALL_COLOR_MAP.get(n, "#ccc") for n in due_sorted.index],
        text=due_sorted["미출현간격"].tolist(),
        textposition="outside", textfont_size=8,
    ))
    fig.update_layout(
        xaxis=dict(tickmode="linear", tick0=1, dtick=1),
        xaxis_title="번호", yaxis_title="미출현 간격 (회차)",
        height=380, showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**오래 안 나온 번호 Top 10**")
        top_due = due_df.head(10)
        balls_html = "".join(ball_html(n) for n in top_due.index.tolist())
        st.markdown(f'<div class="ball-row">{balls_html}</div>', unsafe_allow_html=True)
        st.dataframe(top_due, use_container_width=True)
    with col2:
        st.markdown("**최근에 자주 나온 번호 Top 10**")
        recent_hot = due_df.sort_values("미출현간격").head(10)
        balls_html = "".join(ball_html(n) for n in recent_hot.index.tolist())
        st.markdown(f'<div class="ball-row">{balls_html}</div>', unsafe_allow_html=True)
        st.dataframe(recent_hot, use_container_width=True)


# ═══════════════════════════════════════
# TAB 4: 번호 예측
# ═══════════════════════════════════════
with tab4:
    st.header("번호 예측")
    st.info("⚠️ 로또는 완전 무작위 추첨입니다. 예측 결과는 통계적 패턴 기반 참고용이며, 실제 당첨을 보장하지 않습니다.")

    if not (use_weighted or use_lstm or use_ga):
        st.warning("사이드바에서 최소 1개 이상의 모델을 선택하세요.")
    else:
        if st.button("🎯 번호 예측 실행", type="primary", use_container_width=True):
            df_full = df_raw.sort_values("회차").reset_index(drop=True)

            if use_weighted:
                with st.spinner("가중 확률 모델 실행 중..."):
                    m1 = WeightedProbModel(recent_n=min(300, len(df_full)))
                    m1.fit(df_full)
                    pred1 = m1.predict(n_sets=n_sets)
                    top1 = m1.top_numbers(10)
                    history.save("가중확률모델", pred1, top1)
                st.subheader("📌 Model 1: 가중 확률 모델")
                for i, combo in enumerate(pred1, 1):
                    balls_html = "".join(ball_html(n) for n in combo)
                    st.markdown(
                        f'<div class="pred-card"><b>조합 {i}</b>: <span class="ball-row">{balls_html}</span></div>',
                        unsafe_allow_html=True
                    )
                st.markdown(f"**추천 번호 Top 10:** " + "".join(ball_html(n) for n in top1), unsafe_allow_html=True)
                st.markdown("---")

            if use_lstm:
                with st.spinner("LSTM 학습 중... (수분 소요)"):
                    m2 = LSTMModel(window_size=30, epochs=20)
                    m2.fit(df_full)
                    pred2 = m2.predict(n_sets=n_sets)
                    top2 = m2.top_numbers(10)
                    history.save("LSTM딥러닝", pred2, top2)
                st.subheader("🧠 Model 2: LSTM 딥러닝")
                for i, combo in enumerate(pred2, 1):
                    balls_html = "".join(ball_html(n) for n in combo)
                    st.markdown(
                        f'<div class="pred-card"><b>조합 {i}</b>: <span class="ball-row">{balls_html}</span></div>',
                        unsafe_allow_html=True
                    )
                st.markdown(f"**추천 번호 Top 10:** " + "".join(ball_html(n) for n in top2), unsafe_allow_html=True)
                st.markdown("---")

            if use_ga:
                with st.spinner("GA + 랜덤포레스트 최적화 중... (수분 소요)"):
                    m3 = GARandomForestModel(n_estimators=50, ga_generations=50, ga_pop_size=100)
                    m3.fit(df_full)
                    pred3 = m3.predict(n_sets=n_sets)
                    top3 = m3.top_numbers(10)
                    history.save("GA+랜덤포레스트", pred3, top3)
                st.subheader("🧬 Model 3: GA + 랜덤포레스트")
                for i, combo in enumerate(pred3, 1):
                    balls_html = "".join(ball_html(n) for n in combo)
                    st.markdown(
                        f'<div class="pred-card"><b>조합 {i}</b>: <span class="ball-row">{balls_html}</span></div>',
                        unsafe_allow_html=True
                    )
                st.markdown(f"**추천 번호 Top 10:** " + "".join(ball_html(n) for n in top3), unsafe_allow_html=True)


# ═══════════════════════════════════════
# TAB 5: 백테스트
# ═══════════════════════════════════════
with tab5:
    st.header("백테스트 & 모델 검증")
    st.markdown("과거 데이터로 학습 → 실제 회차 예측 → 매칭 개수를 측정합니다.")

    test_rounds = st.slider("검증 회차 수", 10, 100, 30)

    if st.button("🔬 백테스트 실행", type="primary", use_container_width=True):
        df_full = df_raw.sort_values("회차").reset_index(drop=True)
        results = {}

        with st.spinner("가중 확률 모델 백테스트 중..."):
            from predictor import backtest
            m1 = WeightedProbModel(recent_n=200)
            bt1 = backtest(df_full, m1, test_rounds=test_rounds, window=300)
            results["가중확률"] = bt1

        # 결과 시각화
        st.subheader("모델별 매칭 분포")
        fig = make_subplots(rows=1, cols=len(results),
                            subplot_titles=list(results.keys()))
        for idx, (name, bt) in enumerate(results.items(), 1):
            dist = bt["distribution"]
            xs = sorted(dist.keys())
            fig.add_trace(
                go.Bar(x=[str(k) + "개" for k in xs], y=[dist[k] for k in xs],
                       name=name, marker_color="#7F77DD"),
                row=1, col=idx
            )
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("결과 요약")
        summary = []
        for name, bt in results.items():
            summary.append({
                "모델": name,
                "평균 매칭": f"{bt['avg_match']:.2f}개",
                "3개 이상 비율": f"{sum(v for k, v in bt['distribution'].items() if k >= 3) / test_rounds * 100:.1f}%",
                "최고 매칭": f"{max(bt['results'])}개",
            })
        st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
        st.caption("※ 랜덤 기대값은 약 0.8개. 3개 이상은 5등 수준.")

# ═══════════════════════════════════════
# TAB 6: 예측 이력
# ═══════════════════════════════════════
with tab6:
    st.header("예측 이력")

    all_history = history.load_all()

    if not all_history:
        st.info("아직 저장된 이력이 없습니다. '번호 예측' 탭에서 예측을 실행하세요.")
    else:
        # 요약 지표
        col1, col2, col3 = st.columns(3)
        col1.metric("총 예측 횟수", f"{len(all_history)}건")
        models_used = list({r["model"] for r in all_history})
        col2.metric("사용 모델 수", f"{len(models_used)}종")
        col3.metric("최근 예측일", all_history[-1]["datetime"][:10])

        # 모델 필터
        model_filter = st.multiselect(
            "모델 필터", options=models_used, default=models_used
        )
        filtered = [r for r in reversed(all_history) if r["model"] in model_filter]

        st.markdown(f"**{len(filtered)}건 표시 중**")

        for record in filtered:
            with st.expander(
                f"#{record['id']}  {record['datetime']}  |  {record['model']}  "
                f"({len(record['predictions'])}조합)",
                expanded=False,
            ):
                # 번호 조합 표시
                for i, combo in enumerate(record["predictions"], 1):
                    balls_html = "".join(ball_html(n) for n in combo)
                    st.markdown(
                        f'<div class="pred-card"><b>조합 {i}</b>: '
                        f'<span class="ball-row">{balls_html}</span></div>',
                        unsafe_allow_html=True,
                    )

                # 추천 번호
                if record.get("top_numbers"):
                    st.markdown(
                        "**추천 번호 Top 10:** "
                        + "".join(ball_html(n) for n in record["top_numbers"]),
                        unsafe_allow_html=True,
                    )

                # 메모 & 삭제
                col_a, col_b = st.columns([4, 1])
                with col_a:
                    if record.get("memo"):
                        st.caption(f"메모: {record['memo']}")
                with col_b:
                    if st.button("🗑 삭제", key=f"del_{record['id']}"):
                        history.delete(record["id"])
                        st.rerun()

        # 전체 CSV 다운로드
        st.markdown("---")
        rows = []
        for r in all_history:
            for i, combo in enumerate(r["predictions"], 1):
                rows.append({
                    "ID": r["id"],
                    "일시": r["datetime"],
                    "모델": r["model"],
                    "조합번호": i,
                    "번호1": combo[0], "번호2": combo[1], "번호3": combo[2],
                    "번호4": combo[3], "번호5": combo[4], "번호6": combo[5],
                    "메모": r.get("memo", ""),
                })
        import pandas as pd
        history_csv = pd.DataFrame(rows).to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            "📥 전체 이력 CSV 다운로드",
            data=history_csv,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

if __name__ == "__main__":
    pass
