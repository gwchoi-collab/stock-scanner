import streamlit as st
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.signal import argrelextrema
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="나만의 주식 패턴 스캐너", layout="wide")
st.title("📈 나만의 차트 패턴 종목 발굴기")

# 세션 상태 초기화
if 'scan_results' not in st.session_state:
    st.session_state['scan_results'] = None
if 'scan_info' not in st.session_state:
    st.session_state['scan_info'] = None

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

# 메인 화면 상단에 현재 선택된 검색 조건 미리보기 표시 (모바일 편의성)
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

        # ---------------------------------------------------------
        # 패턴 1: 240선 아래 20일선·60일선 쌍바닥(갈매기 파동)
        # ---------------------------------------------------------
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

        # ---------------------------------------------------------
        # 패턴 2: 이평선 퍼펙트 패턴
        # ---------------------------------------------------------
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

        # ---------------------------------------------------------
        # 패턴 3: 월봉 녹색 캔들 (중간 양봉 허용 누적 9단계 하락)
        # ---------------------------------------------------------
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
# 차트 데이터 조회 및 Plotly 차트 생성 함수
# ---------------------------------------------------------
@st.cache_data(ttl=600)
def get_chart_data(code):
    start_dt = (datetime.now() - timedelta(days=365 * 20)).strftime('%Y-%m-%d')
    df = fdr.DataReader(code, start_dt)
    return df

def plot_candlestick_with_ma(df_raw, timeframe, stock_name, stock_code):
    if timeframe == "일봉":
        df = df_raw.copy()
        display_bars = 120
    elif timeframe == "주봉":
        df = df_raw.resample('W').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        display_bars = 100
    elif timeframe == "월봉":
        df = df_raw.resample('ME').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        display_bars = 80
    elif timeframe == "년봉":
        df = df_raw.resample('YE').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        display_bars = 30

    ma_configs = [
        (5, 'MA5', '#FF00FF'),    # 자홍색
        (20, 'MA20', '#FFA500'),  # 주황색
        (60, 'MA60', '#008000'),  # 초록색
        (120, 'MA120', '#808080'),# 회색
        (240, 'MA240', '#000000') # 검은색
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

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=x_dates,
        open=df_plot['Open'],
        high=df_plot['High'],
        low=df_plot['Low'],
        close=df_plot['Close'],
        increasing_line_color='#E74C3C',
        decreasing_line_color='#3498DB',
        name='캔들'
    ))

    for period, col_name, color in ma_configs:
        if df_plot[col_name].notna().any():
            fig.add_trace(go.Scatter(
                x=x_dates,
                y=df_plot[col_name],
                mode='lines',
                line=dict(color=color, width=1.5),
                name=f'{period}선'
            ))

    fig.update_layout(
        title=f"{timeframe} 차트",
        xaxis_rangeslider_visible=False,
        xaxis_type='category',
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_xaxes(nticks=8)
    fig.update_yaxes(tickformat=",d")

    return fig

# ---------------------------------------------------------
# 팝업(모달) 차트 함수 (@st.dialog)
# ---------------------------------------------------------
@st.dialog("📊 종목 상세 차트", width="large")
def show_chart_popup(stock_name, stock_code):
    st.markdown(f"### **{stock_name}** (`{stock_code}`)")

    with st.spinner("차트 데이터를 불러오는 중입니다..."):
        df_chart_raw = get_chart_data(stock_code)

    if df_chart_raw is not None and not df_chart_raw.empty:
        tab1, tab2, tab3, tab4 = st.tabs(["일봉", "주봉", "월봉", "년봉"])
        config = {'displayModeBar': False}

        with tab1:
            st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "일봉", stock_name, stock_code), use_container_width=True, config=config)
        with tab2:
            st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "주봉", stock_name, stock_code), use_container_width=True, config=config)
        with tab3:
            st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "월봉", stock_name, stock_code), use_container_width=True, config=config)
        with tab4:
            st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "년봉", stock_name, stock_code), use_container_width=True, config=config)
    else:
        st.error("차트 데이터를 불러오지 못했습니다.")

# ---------------------------------------------------------
# 실행 버튼 및 스캔 로직
# ---------------------------------------------------------
if st.button("🚀 전 종목 스캔 시작"):
    df_stocks = get_krx_stocks()
    total_count = len(df_stocks)

    days_back = 1460 if pattern.startswith("3.") else 480
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
    min_amt_won = min_amount * 100_000_000

    progress_bar = st.progress(0)
    status_text = st.empty()
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(analyze_stock, row, pattern, min_amt_won, start_date, end_date, price_basis): idx
            for idx, row in df_stocks.iterrows()
        }
        completed = 0
        for future in as_completed(futures):
            completed += 1
            if completed % 20 == 0 or completed == total_count:
                progress_bar.progress(completed / total_count)
                status_text.text(f"진행 중... ({completed} / {total_count} 종목 분석 완료)")
            res = future.result()
            if res is not None:
                results.append(res)

    # 스캔에 사용된 실제 조건과 시각을 세션에 저장
    scan_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    st.session_state['scan_info'] = {
        'pattern': pattern,
        'min_amount': min_amount,
        'price_basis': price_basis if pattern.startswith("3.") else None,
        'total_scanned': total_count,
        'scan_time': scan_time
    }

    if results:
        st.session_state['scan_results'] = pd.DataFrame(results).sort_values(by='거래대금(억)', ascending=False).reset_index(drop=True)
    else:
        st.session_state['scan_results'] = pd.DataFrame()

# ---------------------------------------------------------
# 결과 출력 및 종목 선택 시 팝업 차트 호출
# ---------------------------------------------------------
if st.session_state['scan_results'] is not None:
    result_df = st.session_state['scan_results']
    info = st.session_state['scan_info']

    # 검색된 조건 요약 박스 출력
    if info:
        cond_details = f"**🔍 적용된 검색 조건** ({info['scan_time']} 기준 / 전체 {info['total_scanned']:,}종목 스캔)\n"
        cond_details += f"- **선택 패턴:** {info['pattern']}\n"
        cond_details += f"- **최소 거래대금:** {info['min_amount']:,}억 원 이상"
        if info['price_basis']:
            cond_details += f"\n- **하락 갱신 기준:** {info['price_basis']}"
        st.info(cond_details)

    if not result_df.empty:
        st.success(f"✅ 총 {len(result_df)}개 종목이 포착되었습니다.")

        # 1. 모바일 터치용 드롭다운 메뉴
        stock_options = ["▼ 차트를 볼 종목을 선택하세요 (터치 시 팝업)"] + [
            f"{row['종목명']} ({row['종목코드']}) - {row['현재가']:,}원"
            for _, row in result_df.iterrows()
        ]
        selected_option = st.selectbox("📱 모바일 간편 종목 선택", stock_options)

        # 2. PC/태블릿용 표 행 클릭
        event = st.dataframe(
            result_df,
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row"
        )

        csv_data = result_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
        st.download_button(
            label="📥 검색 결과 엑셀(CSV) 다운로드",
            data=csv_data,
            file_name=f"stock_scan_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

        # 선택된 종목 판별 후 팝업 띄우기
        sel_code = None
        sel_name = None

        if selected_option != stock_options[0]:
            sel_idx = stock_options.index(selected_option) - 1
            sel_code = result_df.iloc[sel_idx]['종목코드']
            sel_name = result_df.iloc[sel_idx]['종목명']
        elif event.selection.rows:
            sel_idx = event.selection.rows[0]
            sel_code = result_df.iloc[sel_idx]['종목코드']
            sel_name = result_df.iloc[sel_idx]['종목명']

        if sel_code and sel_name:
            show_chart_popup(sel_name, sel_code)
    else:
        st.warning("조건에 일치하는 종목이 없습니다. 왼쪽 사이드바에서 조건을 조정해 보세요.")
