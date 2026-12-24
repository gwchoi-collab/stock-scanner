import streamlit as st
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import threading
import time
from scipy.signal import argrelextrema
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="나만의 주식 패턴 스캐너", layout="wide")
st.title("📈 나만의 차트 패턴 종목 발굴기")

# ---------------------------------------------------------
# 서버 메모리에 스캔 상태를 저장하는 백그라운드 매니저 (브라우저 이탈 방어)
# ---------------------------------------------------------
@st.cache_resource
def get_scan_manager():
    return {
        "is_running": False,
        "completed": 0,
        "total": 0,
        "results": None,
        "scan_info": None,
        "job_id": 0
    }

manager = get_scan_manager()

# 사이드바 설정
st.sidebar.header("🔍 검색 조건 설정")
pattern = st.sidebar.selectbox(
    "검색할 차트 패턴을 선택하세요",
    [
        "1. 240선 아래 쌍바닥(갈매기)",
        "2. 이평선 퍼펙트 패턴 (240선 위 60선 2파 & 20선 2파 시작)",
        "3. 월봉 녹색 캔들 (중간 양봉 포함 누적 9단계 이상 하락)"
    ]
)

min_amount = st.sidebar.number_input("최소 일 거래대금 (억 원)", min_value=0, value=50, step=10)
max_workers = st.sidebar.slider("동시 스캔 속도 (스레드 수)", min_value=5, max_value=30, value=15)

price_basis = "종가(Close)"
if pattern.startswith("3."):
    price_basis = st.sidebar.radio(
        "하락 갱신 비교 기준",
        ["종가(Close)", "저가(Low)"],
        help="이전 하락 캔들의 종가보다 낮으면 카운트할지, 저가보다 낮으면 카운트할지 선택합니다."
    )

# 메인 화면 상단 현재 설정 조건 표시
current_cond_text = f"**📌 현재 설정 조건:** {pattern} | **최소 거래대금:** {min_amount:,}억 원 이상"
if pattern.startswith("3."):
    current_cond_text += f" | **비교 기준:** {price_basis}"
st.caption(current_cond_text)

@st.cache_data(ttl=3600)
def get_krx_stocks():
    df_krx = fdr.StockListing('KRX')
    df_stocks = df_krx[df_krx['Market'].isin(['KOSPI', 'KOSDAQ'])].copy()
    df_stocks = df_stocks[df_stocks['Code'].str.endswith('0')]
    df_stocks = df_stocks[~df_stocks['Name'].str.contains('스팩|리츠|ETN|ETF')]
    return df_stocks[['Code', 'Name', 'Market']]

def analyze_stock(row, pattern_choice, min_amt_won, start_date, end_date, basis):
    code = row['Code']
    name = row['Name']
    market = row['Market']

    try:
        df = fdr.DataReader(code, start_date, end_date)
        if df is None or len(df) < 250:
            return None

        today = df.iloc[-1]
        amount = today['Close'] * today['Volume']
        if amount < min_amt_won:
            return None

        # 패턴 1: 240선 아래 쌍바닥(갈매기)
        if pattern_choice.startswith("1."):
            df['MA20'] = df['Close'].rolling(20).mean()
            df['MA60'] = df['Close'].rolling(60).mean()
            df['MA240'] = df['Close'].rolling(240).mean()

            t = df.iloc[-1]
            p1 = df.iloc[-2]

            if not (t['Close'] < t['MA240']):
                return None

            cond_ma20 = (t['Close'] > t['MA20']) and (t['MA20'] > p1['MA20'])
            cond_ma60 = (t['Close'] > t['MA60']) and (t['MA60'] > p1['MA60'])

            if not (cond_ma20 or cond_ma60):
                return None

            second_bottom = df['Low'].iloc[-10:].min()
            first_bottom = df['Low'].iloc[-40:-10].min()
            mid_high = df['High'].iloc[-25:-5].max()

            if (second_bottom >= first_bottom * 0.98) and (mid_high >= first_bottom * 1.03):
                p_type = []
                if cond_ma20: p_type.append("20일선")
                if cond_ma60: p_type.append("60일선")
                return {
                    '시장': market, '종목코드': code, '종목명': name,
                    '현재가': int(t['Close']),
                    '거래대금(억)': round(amount / 100_000_000, 1),
                    '240선대비(%)': round((t['Close'] / t['MA240'] - 1) * 100, 1),
                    '비고': f"{', '.join(p_type)} 쌍바닥"
                }

        # 패턴 2: 이평선 퍼펙트 패턴
        elif pattern_choice.startswith("2."):
            df['MA20'] = df['Close'].rolling(20).mean()
            df['MA60'] = df['Close'].rolling(60).mean()
            df['MA240'] = df['Close'].rolling(240).mean()

            t = df.iloc[-1]
            p1 = df.iloc[-2]
            p2 = df.iloc[-3]

            if not (t['Close'] > t['MA20'] > t['MA60'] > t['MA240']):
                return None
            if not (t['MA60'] > p1['MA60']):
                return None

            sub_150 = df.iloc[-150:].reset_index(drop=True)
            ma60_vals = sub_150['MA60'].values
            ma240_vals = sub_150['MA240'].values

            ma60_peaks = argrelextrema(ma60_vals, np.greater, order=10)[0]
            ma60_troughs = argrelextrema(ma60_vals, np.less, order=10)[0]

            if len(ma60_peaks) == 0 or len(ma60_troughs) == 0:
                return None
            if not (ma60_peaks[-1] < ma60_troughs[-1] and ma60_vals[ma60_troughs[-1]] > ma240_vals[ma60_troughs[-1]]):
                return None

            if not ((t['MA20'] > p1['MA20']) and (p1['MA20'] <= p2['MA20'] * 1.001)):
                return None

            sub_60 = df.iloc[-60:].reset_index(drop=True)
            ma20_peaks = argrelextrema(sub_60['MA20'].values[:-2], np.greater, order=5)[0]
            if len(ma20_peaks) == 0:
                return None
            if not (sub_60['MA20'].values[ma20_peaks[-1]] > sub_60['MA60'].values[ma20_peaks[-1]]):
                return None

            return {
                '시장': market, '종목코드': code, '종목명': name,
                '현재가': int(t['Close']),
                '거래대금(억)': round(amount / 100_000_000, 1),
                '60선이격도(%)': round((t['Close'] / t['MA60']) * 100, 1),
                '비고': "퍼펙트 패턴 초입"
            }

        # 패턴 3: 월봉 녹색 캔들 (중간 양봉 허용 누적 9단계 하락)
        elif pattern_choice.startswith("3."):
            df_month = df.resample('ME').agg({
                'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'
            }).dropna()

            if len(df_month) < 15:
                return None

            df_month['MA5'] = df_month['Close'].rolling(5).mean()
            col = 'Close' if basis.startswith("종가") else 'Low'
            count = 0
            ref_price = None
            start_price = None

            for i in range(4, len(df_month)):
                row_m = df_month.iloc[i]
                ma5 = row_m['MA5']
                curr_val = row_m[col]

                if row_m['Close'] > ma5:
                    count = 0
                    ref_price = None
                    start_price = None
                    continue

                if count == 0:
                    if row_m['Close'] < ma5 and row_m['Close'] < row_m['Open']:
                        count = 1
                        ref_price = curr_val
                        start_price = df_month.iloc[i - 1]['Close']
                else:
                    if curr_val < ref_price:
                        count += 1
                        ref_price = curr_val

            last_m = df_month.iloc[-1]
            if count >= 9 and last_m['Close'] < last_m['MA5']:
                drop_pct = round((last_m['Close'] / start_price - 1) * 100, 1) if start_price else 0.0
                return {
                    '시장': market, '종목코드': code, '종목명': name,
                    '현재가': int(today['Close']),
                    '거래대금(억)': round(amount / 100_000_000, 1),
                    '누적하락_카운트': f"{count}번째 (녹색캔들)",
                    '하락시작대비(%)': drop_pct
                }

    except Exception:
        return None
    return None

# ---------------------------------------------------------
# 백그라운드 스레드 실행 함수
# ---------------------------------------------------------
def run_background_scan(job_id, df_stocks, pattern_choice, min_amount_val, max_workers_val, price_basis_val):
    total_count = len(df_stocks)
    manager["completed"] = 0
    manager["total"] = total_count
    manager["results"] = None

    days_back = 1460 if pattern_choice.startswith("3.") else 480
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
    min_amt_won = min_amount_val * 100_000_000

    temp_results = []

    with ThreadPoolExecutor(max_workers=max_workers_val) as executor:
        futures = {
            executor.submit(analyze_stock, row, pattern_choice, min_amt_won, start_date, end_date, price_basis_val): idx
            for idx, row in df_stocks.iterrows()
        }
        for future in as_completed(futures):
            if manager["job_id"] != job_id:
                return
            manager["completed"] += 1
            res = future.result()
            if res is not None:
                temp_results.append(res)

    if manager["job_id"] == job_id:
        scan_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        manager["scan_info"] = {
            'pattern': pattern_choice,
            'min_amount': min_amount_val,
            'price_basis': price_basis_val if pattern_choice.startswith("3.") else None,
            'total_scanned': total_count,
            'scan_time': scan_time
        }
        if temp_results:
            manager["results"] = pd.DataFrame(temp_results).sort_values(by='거래대금(억)', ascending=False).reset_index(drop=True)
        else:
            manager["results"] = pd.DataFrame()
        manager["is_running"] = False

# ---------------------------------------------------------
# 네이버 증권 스타일 차트 생성 함수 (기존 5·20·60·120·240선 & 지정 색상 유지)
# ---------------------------------------------------------
@st.cache_data(ttl=600)
def get_chart_data(code):
    start_dt = (datetime.now() - timedelta(days=365 * 20)).strftime('%Y-%m-%d')
    df = fdr.DataReader(code, start_dt)
    return df

def plot_naver_style_chart(df_raw, timeframe, zoom_level="기본"):
    zoom_multiplier = {"확대 (크게)": 0.5, "기본": 1.0, "축소 (길게)": 2.0}[zoom_level]

    if timeframe == "일봉":
        df = df_raw.copy()
        display_bars = int(120 * zoom_multiplier)
    elif timeframe == "주봉":
        df = df_raw.resample('W').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        display_bars = int(100 * zoom_multiplier)
    elif timeframe == "월봉":
        df = df_raw.resample('ME').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        display_bars = int(80 * zoom_multiplier)
    elif timeframe == "년봉":
        df = df_raw.resample('YE').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        display_bars = 30

    # 기존 이평선 종류(5, 20, 60, 120, 240) 및 지정 색상 100% 유지
    ma_configs = [
        (5, 'MA5', '#2979FF'),     # 5선: 파란색
        (20, 'MA20', '#FF1744'),   # 20선: 빨간색
        (60, 'MA60', '#00E676'),   # 60선: 녹색
        (120, 'MA120', '#FFFFFF'), # 120선: 흰색
        (240, 'MA240', '#D500F9')  # 240선: 보라색
    ]
    for period, col_name, _ in ma_configs:
        df[col_name] = df['Close'].rolling(window=period).mean()

    df_plot = df.iloc[-display_bars:].copy()

    if timeframe == "년봉":
        x_dates = df_plot.index.strftime('%Y')
    elif timeframe == "월봉":
        x_dates = df_plot.index.strftime('%Y-%m')
    else:
        x_dates = df_plot.index.strftime('%Y-%m-%d')

    # 네이버 증권 차트처럼 상단(캔들+이평선 75%) / 하단(거래량 25%) 2단 구성
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25]
    )

    # 1단: 네이버 스타일 캔들 (양봉 꽉 찬 빨강, 음봉 꽉 찬 파랑)
    fig.add_trace(go.Candlestick(
        x=x_dates,
        open=df_plot['Open'],
        high=df_plot['High'],
        low=df_plot['Low'],
        close=df_plot['Close'],
        increasing_line_color='#F44336',
        increasing_fillcolor='#F44336',
        decreasing_line_color='#2196F3',
        decreasing_fillcolor='#2196F3',
        name='캔들',
        showlegend=False
    ), row=1, col=1)

    # 1단: 기존 이평선 5개 추가
    for period, col_name, color in ma_configs:
        if df_plot[col_name].notna().any():
            fig.add_trace(go.Scatter(
                x=x_dates,
                y=df_plot[col_name],
                mode='lines',
                line=dict(color=color, width=1.6),
                name=f'{period}'
            ), row=1, col=1)

    # 2단: 네이버 스타일 거래량 막대 (전봉 대비 상승 빨강, 하락 파랑)
    prev_close = df_plot['Close'].shift(1).fillna(df_plot['Open'])
    vol_colors = np.where(df_plot['Close'] >= prev_close, '#F44336', '#2196F3')

    fig.add_trace(go.Bar(
        x=x_dates,
        y=df_plot['Volume'],
        marker_color=vol_colors,
        name='거래량',
        showlegend=False
    ), row=2, col=1)

    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#131722',
        plot_bgcolor='#131722',
        xaxis_rangeslider_visible=False,
        dragmode=False,
        height=470,
        margin=dict(l=5, r=5, t=35, b=10),
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=12, color='#FFFFFF')
        )
    )

    # X축/Y축 고정 및 우측 가격축 배치 (네이버/HTS 차트 스타일)
    fig.update_xaxes(type='category', nticks=6, fixedrange=True, showgrid=True, gridcolor='#2A2E39')
    fig.update_yaxes(tickformat=",d", fixedrange=True, showgrid=True, gridcolor='#2A2E39', side='right', row=1, col=1)
    fig.update_yaxes(tickformat=",d", fixedrange=True, showgrid=False, side='right', row=2, col=1)

    return fig

# ---------------------------------------------------------
# 네이버 차트 스타일 팝업 함수 (@st.dialog)
# ---------------------------------------------------------
@st.dialog("📊 네이버 스타일 상세 차트", width="large")
def show_chart_popup(stock_name, stock_code):
    with st.spinner("차트 데이터를 불러오는 중입니다..."):
        df_chart_raw = get_chart_data(stock_code)

    if df_chart_raw is not None and not df_chart_raw.empty:
        # 네이버 증권 상단 현재가 / 전일비 / 등락률 헤더 구현
        last_row = df_chart_raw.iloc[-1]
        prev_row = df_chart_raw.iloc[-2] if len(df_chart_raw) >= 2 else last_row

        curr_price = int(last_row['Close'])
        diff = curr_price - int(prev_row['Close'])
        diff_pct = (diff / prev_row['Close'] * 100) if prev_row['Close'] > 0 else 0.0

        if diff > 0:
            price_color = "#FF5252"
            arrow = "▲"
        elif diff < 0:
            price_color = "#448AFF"
            arrow = "▼"
        else:
            price_color = "#FFFFFF"
            arrow = "-"

        st.markdown(
            f"""
            <div style="background-color:#1E222D; padding:12px 15px; border-radius:8px; margin-bottom:10px;">
                <div style="font-size:18px; font-weight:bold; color:#FFFFFF;">
                    {stock_name} <span style="font-size:14px; color:#9E9E9E;">({stock_code})</span>
                </div>
                <div style="font-size:24px; font-weight:bold; color:{price_color}; margin-top:2px;">
                    {curr_price:,}원
                    <span style="font-size:15px; margin-left:8px;">
                        {arrow} {abs(diff):,} ({diff_pct:+.2f}%)
                    </span>
                </div>
                <div style="font-size:12px; color:#B0BEC5; margin-top:4px;">
                    시가 {int(last_row['Open']):,} | 고가 {int(last_row['High']):,} | 저가 {int(last_row['Low']):,} | 거래량 {int(last_row['Volume']):,}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        zoom_level = st.radio(
            "🔍 차트 배율",
            ["확대 (크게)", "기본", "축소 (길게)"],
            index=1,
            horizontal=True
        )

        tab1, tab2, tab3, tab4 = st.tabs(["일봉", "주봉", "월봉", "년봉"])
        config = {'displayModeBar': False, 'scrollZoom': False}

        with tab1:
            st.plotly_chart(plot_naver_style_chart(df_chart_raw, "일봉", zoom_level), use_container_width=True, config=config)
        with tab2:
            st.plotly_chart(plot_naver_style_chart(df_chart_raw, "주봉", zoom_level), use_container_width=True, config=config)
        with tab3:
            st.plotly_chart(plot_naver_style_chart(df_chart_raw, "월봉", zoom_level), use_container_width=True, config=config)
        with tab4:
            st.plotly_chart(plot_naver_style_chart(df_chart_raw, "년봉", zoom_level), use_container_width=True, config=config)

        st.link_button(
            f"🔗 네이버 증권에서 '{stock_name}' 웹페이지 열기",
            f"https://naver.com{stock_code}/chart",
            use_container_width=True
        )
    else:
        st.error("차트 데이터를 불러오지 못했습니다.")

# ---------------------------------------------------------
# 시장별 결과 렌더링 헬퍼 함수 (전체 / 코스피 / 코스닥 공통)
# ---------------------------------------------------------
def render_market_section(df_sub, key_prefix):
    if df_sub.empty:
        st.info("해당 시장에서 조건에 일치하는 종목이 없습니다.")
        return None, None

    df_sub = df_sub.reset_index(drop=True)

    stock_options = ["▼ 차트를 볼 종목을 선택하세요 (터치 시 팝업)"] + [
        f"[{row['시장']}] {row['종목명']} ({row['종목코드']}) - {row['현재가']:,}원"
        for _, row in df_sub.iterrows()
    ]
    selected_option = st.selectbox(
        "📱 모바일 간편 종목 선택",
        stock_options,
        key=f"select_{key_prefix}"
    )

    event = st.dataframe(
        df_sub,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"df_{key_prefix}"
    )

    csv_data = df_sub.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
    st.download_button(
        label=f"📥 결과 엑셀(CSV) 다운로드 ({len(df_sub)}종목)",
        data=csv_data,
        file_name=f"stock_scan_{key_prefix}_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        key=f"dl_{key_prefix}"
    )

    if selected_option != stock_options[0]:
        sel_idx = stock_options.index(selected_option) - 1
        return df_sub.iloc[sel_idx]['종목코드'], df_sub.iloc[sel_idx]['종목명']
    elif event.selection.rows:
        sel_idx = event.selection.rows[0]
        return df_sub.iloc[sel_idx]['종목코드'], df_sub.iloc[sel_idx]['종목명']

    return None, None

# ---------------------------------------------------------
# 실행 및 중지 버튼 영역
# ---------------------------------------------------------
col1, col2 = st.columns([2, 1])
with col1:
    start_clicked = st.button(
        "🚀 전 종목 스캔 시작",
        disabled=manager["is_running"],
        use_container_width=True
    )
with col2:
    if manager["is_running"]:
        if st.button("⏹️ 스캔 중지", use_container_width=True):
            manager["job_id"] += 1
            manager["is_running"] = False
            st.warning("스캔이 중지되었습니다.")
            st.rerun()

if start_clicked:
    with st.spinner("🔄 KRX 전 종목 목록을 불러오는 중입니다..."):
        df_stocks = get_krx_stocks()
    manager["job_id"] += 1
    manager["is_running"] = True
    manager["completed"] = 0
    manager["total"] = len(df_stocks)
    current_job = manager["job_id"]
    thread = threading.Thread(
        target=run_background_scan,
        args=(current_job, df_stocks, pattern, min_amount, max_workers, price_basis),
        daemon=True
    )
    thread.start()
    st.rerun()

# ---------------------------------------------------------
# 진행 상황 모니터링 (실시간 로딩바 + 백분율 표시)
# ---------------------------------------------------------
if manager["is_running"]:
    total = manager["total"] if manager["total"] > 0 else 1
    comp = manager["completed"]
    ratio = min(comp / total, 1.0)
    pct = ratio * 100

    with st.container(border=True):
        st.markdown(f"### ⏳ 전 종목 패턴 스캔 진행 중... **{pct:.1f}%**")
        st.progress(ratio, text=f"{comp:,} / {total:,} 종목 분석 완료 (다른 앱을 보다가 돌아오셔도 유지됩니다)")
    time.sleep(0.6)
    st.rerun()

# ---------------------------------------------------------
# 결과 출력 (코스피 / 코스닥 탭 구분) 및 팝업 차트 호출
# ---------------------------------------------------------
if not manager["is_running"] and manager["results"] is not None:
    result_df = manager["results"]
    info = manager["scan_info"]

    if info:
        cond_details = f"**🔍 적용된 검색 조건** ({info['scan_time']} 기준 / 전체 {info['total_scanned']:,}종목 스캔)\n"
        cond_details += f"- **선택 패턴:** {info['pattern']}\n"
        cond_details += f"- **최소 거래대금:** {info['min_amount']:,}억 원 이상"
        if info['price_basis']:
            cond_details += f"\n- **하락 갱신 기준:** {info['price_basis']}"
        st.info(cond_details)

    if not result_df.empty:
        kospi_df = result_df[result_df['시장'] == 'KOSPI']
        kosdaq_df = result_df[result_df['시장'] == 'KOSDAQ']

        st.success(
            f"✅ 총 **{len(result_df)}개** 종목 포착 "
            f"(🔵 코스피 **{len(kospi_df)}개** / 🔴 코스닥 **{len(kosdaq_df)}개**)"
        )

        # 전체 / 코스피 / 코스닥 탭으로 구분
        tab_all, tab_kospi, tab_kosdaq = st.tabs([
            f"📋 전체 ({len(result_df)})",
            f"🔵 코스피 ({len(kospi_df)})",
            f"🔴 코스닥 ({len(kosdaq_df)})"
        ])

        selected_target = None

        with tab_all:
            code_all, name_all = render_market_section(result_df, "all")
            if code_all:
                selected_target = (name_all, code_all)

        with tab_kospi:
            code_kp, name_kp = render_market_section(kospi_df, "kospi")
            if code_kp:
                selected_target = (name_kp, code_kp)

        with tab_kosdaq:
            code_kd, name_kd = render_market_section(kosdaq_df, "kosdaq")
            if code_kd:
                selected_target = (name_kd, code_kd)

        if selected_target:
            show_chart_popup(selected_target[0], selected_target[1])
    else:
        st.warning("조건에 일치하는 종목이 없습니다. 왼쪽 사이드바에서 조건을 조정해 보세요.")
