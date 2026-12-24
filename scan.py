import streamlit as st
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
import requests
import re
import xml.etree.ElementTree as ET
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from bs4 import BeautifulSoup
from scipy.signal import argrelextrema
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="나만의 주식 패턴 스캐너", layout="wide")
st.title("📈 나만의 차트 패턴 종목 발굴기")

# 세션 상태 초기화
if 'scan_results' not in st.session_state:
    st.session_state['scan_results'] = None
if 'scan_info' not in st.session_state:
    st.session_state['scan_info'] = None
if 'prev_selections' not in st.session_state:
    st.session_state['prev_selections'] = {"all": None, "kospi": None, "kosdaq": None}

# 사이드바 설정
st.sidebar.header("🔍 1. 차트 패턴 조건")
pattern = st.sidebar.selectbox(
    "검색할 차트 패턴을 선택하세요",
    [
        "0. 차트 패턴 무관 (컨센서스 조건만 단독 검색)",
        "1. 240선 아래 쌍바닥(갈매기)",
        "2. 이평선 퍼펙트 패턴 (240선 위 60선 2파 & 20선 2파 시작)",
        "3. 월봉 녹색 캔들 (중간 양봉 포함 누적 9단계 이상 하락)"
    ],
    index=0
)

min_amount = st.sidebar.number_input("최소 일 거래대금 (억 원)", min_value=0, value=50, step=10)

price_basis = "종가(Close)"
if pattern.startswith("3."):
    price_basis = st.sidebar.radio(
        "하락 갱신 비교 기준",
        ["종가(Close)", "저가(Low)"],
        help="이전 하락 캔들의 종가보다 낮으면 카운트할지, 저가보다 낮으면 카운트할지 선택합니다."
    )

st.sidebar.divider()
st.sidebar.header("💰 2. 컨센서스 영업이익 조건")

use_consensus = st.sidebar.checkbox(
    "영업이익 컨센서스 성장 필터 적용",
    value=True,
    help="설정한 내년 또는 내후년 영업이익 증가율 기준을 만족하는 종목만 추출합니다."
)

col_g1, col_g2 = st.sidebar.columns(2)
with col_g1:
    min_growth_y1 = st.number_input(
        "내년 증가율(%↑)",
        min_value=0,
        max_value=1000,
        value=50,
        step=10
    )
with col_g2:
    min_growth_y2 = st.number_input(
        "내후년 증가율(%↑)",
        min_value=0,
        max_value=2000,
        value=100,
        step=10
    )

include_turnaround = st.sidebar.checkbox(
    "적자 → 흑자전환 종목 포함",
    value=True,
    help="올해 영업이익이 적자(-)이고 내년 또는 내후년 흑자(+)로 전환되는 종목을 포함할지 선택합니다."
)

st.sidebar.divider()
max_workers = st.sidebar.slider("동시 스캔 속도 (스레드 수)", min_value=5, max_value=30, value=15)

effective_consensus = True if pattern.startswith("0.") else use_consensus

current_cond_text = f"**📌 현재 설정:** {pattern} | **거래대금:** {min_amount:,}억↑"
if pattern.startswith("3."):
    current_cond_text += f" | **기준:** {price_basis}"
if effective_consensus:
    current_cond_text += f" | **컨센서스:** 내년 +{min_growth_y1}%↑ 또는 내후년 +{min_growth_y2}%↑"
st.caption(current_cond_text)

# ---------------------------------------------------------
# 네이버 공식 도메인 조립 함수
# ---------------------------------------------------------
def get_naver_host(sub_list):
    return "https://" + ".".join(sub_list + ["naver", "com"])

def make_naver_url(kind, code=""):
    c = str(code).zfill(6)
    h_mobile = get_naver_host(["m", "stock"])
    h_web = get_naver_host(["stock"])
    h_fin = get_naver_host(["finance"])
    h_fchart = get_naver_host(["fchart", "stock"])

    if kind == "market":
        return f"{h_mobile}/api/stocks/marketValue/"
    elif kind == "annual_api":
        return f"{h_mobile}/api/stock/{c}/finance/annual"
    elif kind == "pc_item":
        return f"{h_fin}/item/main.naver?code={c}"
    elif kind == "fchart":
        return f"{h_fchart}/sise.nhn?symbol={c}&timeframe=day&count=5000&requestType=0"
    elif kind == "web_chart":
        return f"{h_web}/domestic/stock/{c}/chart"
    elif kind == "web_cons":
        return f"{h_web}/domestic/stock/{c}/info/consensus"
    return h_mobile

# ---------------------------------------------------------
# 1. 전 종목 목록 + 현재가 + 당일 거래대금 수집
# ---------------------------------------------------------
@st.cache_data(ttl=1800)
def get_krx_stocks():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
    }
    all_rows = []
    base_api = make_naver_url("market")

    for mkt in ["KOSPI", "KOSDAQ"]:
        page = 1
        while True:
            try:
                url = f"{base_api}{mkt}?page={page}&pageSize=100"
                resp = requests.get(url, headers=headers, timeout=6)
                if resp.status_code != 200:
                    break
                data = resp.json()
                stocks = data.get("stocks", [])
                if not stocks:
                    break

                for s in stocks:
                    code = str(s.get("itemCode", "")).strip()
                    name = str(s.get("stockName", "")).strip()
                    if not code.endswith("0"):
                        continue
                    if any(k in name for k in ["스팩", "리츠", "ETN", "ETF"]):
                        continue

                    close_str = str(s.get("closePrice", "0")).replace(",", "").strip()
                    vol_str = str(s.get("accumulatedTradingVolume", "0")).replace(",", "").strip()
                    val_str = str(s.get("accumulatedTradingValue", "0")).replace(",", "").strip()

                    close_val = float(close_str) if close_str.replace(".", "").isdigit() else 0.0
                    vol_val = float(vol_str) if vol_str.replace(".", "").isdigit() else 0.0

                    if val_str.replace(".", "").isdigit() and float(val_str) > 0:
                        amount_eok = round(float(val_str) / 100.0, 1)
                    else:
                        amount_eok = round((close_val * vol_val) / 100_000_000.0, 1)

                    all_rows.append({
                        "Code": code,
                        "Name": name,
                        "Market": mkt,
                        "Close": int(close_val),
                        "AmountEok": amount_eok
                    })

                if len(stocks) < 100:
                    break
                page += 1
            except Exception:
                break

    if not all_rows:
        try:
            df_krx = fdr.StockListing('KRX')
            df_sub = df_krx[df_krx['Market'].isin(['KOSPI', 'KOSDAQ'])].copy()
            df_sub = df_sub[df_sub['Code'].str.endswith('0')]
            df_sub = df_sub[~df_sub['Name'].str.contains('스팩|리츠|ETN|ETF')]
            for _, r in df_sub.iterrows():
                all_rows.append({
                    "Code": r['Code'],
                    "Name": r['Name'],
                    "Market": r['Market'],
                    "Close": int(r.get('Close', 0)),
                    "AmountEok": round(float(r.get('Amount', 0)) / 100_000_000, 1)
                })
        except Exception:
            pass

    return pd.DataFrame(all_rows)

# ---------------------------------------------------------
# 2. 네이버 증권 일봉 시세 조회 (fchart XML API)
# ---------------------------------------------------------
def fetch_daily_ohlcv(code, count=600):
    try:
        c = str(code).zfill(6)
        h_fchart = get_naver_host(["fchart", "stock"])
        url = f"{h_fchart}/sise.nhn?symbol={c}&timeframe=day&count={count}&requestType=0"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=6)
        if resp.status_code != 200:
            return None

        root = ET.fromstring(resp.text)
        items = root.findall(".//item")
        if not items:
            return None

        rows = []
        for it in items:
            parts = it.attrib.get("data", "").split("|")
            if len(parts) >= 6:
                rows.append({
                    "Date": pd.to_datetime(parts[0], format="%Y%m%d"),
                    "Open": float(parts[1]),
                    "High": float(parts[2]),
                    "Low": float(parts[3]),
                    "Close": float(parts[4]),
                    "Volume": float(parts[5])
                })
        if not rows:
            return None
        return pd.DataFrame(rows).set_index("Date").sort_index()
    except Exception:
        return None

# ---------------------------------------------------------
# 3. 네이버 금융 자체 서버 영업이익 조회
# ---------------------------------------------------------
def parse_number(val_str):
    if val_str is None:
        return None
    s = str(val_str).replace(',', '').replace(' ', '').strip()
    if s in ['', '-', 'N/A', 'None', 'nan', '적자지속', '적자전환', '흑자전환']:
        return None
    try:
        return float(s)
    except ValueError:
        return None

def fetch_naver_op_dict(code):
    code_str = str(code).zfill(6)
    op_dict = {}

    # 1차: 모바일 네이버 증권 연간 실적 API
    try:
        headers_m = {
            "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/124.0.0.0 Mobile Safari/537.36",
            "Referer": make_naver_url("web_cons", code_str)
        }
        resp = requests.get(make_naver_url("annual_api", code_str), headers=headers_m, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            f_info = data.get("financeInfo", {})
            tr_titles = f_info.get("trTitleList", [])
            row_list = f_info.get("rowList", [])

            op_row = None
            for r in row_list:
                t_name = str(r.get("title", ""))
                if "영업이익" in t_name and "률" not in t_name:
                    op_row = r.get("columns", {})
                    break

            if op_row:
                for t_item in tr_titles:
                    key = str(t_item.get("key", ""))
                    title = str(t_item.get("title", ""))
                    yr = None
                    if len(key) >= 4 and key[:4].isdigit():
                        yr = int(key[:4])
                    else:
                        m = re.search(r"(20\d{2})", title)
                        if m:
                            yr = int(m.group(1))

                    if yr is not None:
                        cell = op_row.get(key, {})
                        val = parse_number(cell.get("value"))
                        if val is None:
                            val = parse_number(cell.get("displayValue"))
                        if val is not None:
                            op_dict[yr] = val
    except Exception:
        pass

    # 2차: PC 네이버 금융 종목메인 기업실적분석 테이블
    try:
        headers_pc = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
        }
        resp = requests.get(make_naver_url("pc_item", code_str), headers=headers_pc, timeout=6)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.content, "html.parser")
            table = soup.select_one("div.cop_analysis table")
            if table:
                thead_trs = table.select("thead tr")
                if len(thead_trs) >= 2:
                    ths = thead_trs[1].select("th")
                    years = []
                    for th in ths:
                        txt = th.get_text(strip=True)
                        m = re.search(r"(20\d{2})\.\d{2}", txt)
                        years.append(int(m.group(1)) if m else None)

                    for tr in table.select("tbody tr"):
                        th_title = tr.select_one("th")
                        if th_title:
                            row_name = th_title.get_text(strip=True)
                            if "영업이익" in row_name and "률" not in row_name:
                                tds = tr.select("td")
                                for yr, td in zip(years, tds):
                                    if yr is not None and yr not in op_dict:
                                        val = parse_number(td.get_text(strip=True))
                                        if val is not None:
                                            op_dict[yr] = val
                                break
    except Exception:
        pass

    return op_dict

def check_naver_consensus(code, target_y1_pct=50.0, target_y2_pct=100.0, allow_turnaround=True):
    op_dict = fetch_naver_op_dict(code)
    if not op_dict:
        return None

    curr_year = datetime.now().year
    op_y0 = op_dict.get(curr_year)      # 올해(2026)
    op_y1 = op_dict.get(curr_year + 1)  # 내년(2027)
    op_y2 = op_dict.get(curr_year + 2)  # 내후년(2028)

    if op_y1 is None and op_y2 is None and (curr_year - 1) in op_dict and curr_year in op_dict:
        curr_year = curr_year - 1
        op_y0 = op_dict.get(curr_year)
        op_y1 = op_dict.get(curr_year + 1)
        op_y2 = op_dict.get(curr_year + 2)

    if op_y0 is None:
        return None

    cond_y1 = False
    cond_y2 = False
    y1_str = "-"
    y2_str = "-"

    if op_y1 is not None:
        if op_y0 > 0:
            growth_y1 = ((op_y1 - op_y0) / abs(op_y0)) * 100
            y1_str = f"{growth_y1:+.0f}%"
            if growth_y1 >= float(target_y1_pct):
                cond_y1 = True
        elif op_y0 <= 0 and op_y1 > 0:
            y1_str = "흑자전환"
            if allow_turnaround:
                cond_y1 = True

    if op_y2 is not None:
        if op_y0 > 0:
            growth_y2 = ((op_y2 - op_y0) / abs(op_y0)) * 100
            y2_str = f"{growth_y2:+.0f}%"
            if growth_y2 >= float(target_y2_pct):
                cond_y2 = True
        elif op_y0 <= 0 and op_y2 > 0:
            y2_str = "흑자전환"
            if allow_turnaround:
                cond_y2 = True

    if cond_y1 or cond_y2:
        op_summary = f"{op_y0:.0f} → {op_y1:.0f}" if op_y1 is not None else f"{op_y0:.0f} → -"
        if op_y2 is not None:
            op_summary += f" → {op_y2:.0f}억"
        else:
            op_summary += "억"

        return {
            "기준연도": f"{curr_year}→{curr_year+1}",
            "영업이익추이": op_summary,
            "내년증감": y1_str,
            "내후년증감": y2_str
        }

    return None

# 사이드바 진단 버튼
st.sidebar.divider()
if st.sidebar.button("🔧 데이터 수신 진단 (삼성전자)"):
    df_test = get_krx_stocks()
    st.sidebar.write(f"1. 수집된 전 종목 수: **{len(df_test)}개**")
    df_ohlcv = fetch_daily_ohlcv("005930", count=30)
    st.sidebar.write(f"2. 삼성전자 시세 봉 수: **{len(df_ohlcv) if df_ohlcv is not None else 0}개**")
    op_test = fetch_naver_op_dict("005930")
    if op_test:
        st.sidebar.success(f"3. 컨센서스 영업이익: {op_test}")
    else:
        st.sidebar.error("3. 컨센서스 수신 실패")

# ---------------------------------------------------------
# 종목별 분석 함수
# ---------------------------------------------------------
def analyze_stock(row_dict, pattern_choice, min_amt_eok, bar_count, basis, check_cons, g_y1, g_y2, allow_turn):
    code = row_dict['Code']
    name = row_dict['Name']
    market = row_dict['Market']
    amount_eok = float(row_dict.get('AmountEok', 0))

    if amount_eok < min_amt_eok:
        return None

    try:
        # 패턴 0번: 차트 패턴 무관 (컨센서스 조건만 단독 검색)
        if pattern_choice.startswith("0."):
            cons_info = check_naver_consensus(
                code,
                target_y1_pct=g_y1,
                target_y2_pct=g_y2,
                allow_turnaround=allow_turn
            )
            if cons_info is None:
                return None

            result_dict = {
                '시장': market,
                '종목코드': code,
                '종목명': name,
                '현재가': int(row_dict.get('Close', 0)),
                '거래대금(억)': amount_eok
            }
            result_dict.update(cons_info)
            return result_dict

        # 패턴 1~3번: 네이버 fchart API로 과거 시세 조회
        df = fetch_daily_ohlcv(code, count=bar_count)
        if df is None or len(df) < 250:
            return None

        today = df.iloc[-1]
        result_dict = None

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
                result_dict = {
                    '시장': market, '종목코드': code, '종목명': name,
                    '현재가': int(t['Close']),
                    '거래대금(억)': amount_eok,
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

            result_dict = {
                '시장': market, '종목코드': code, '종목명': name,
                '현재가': int(t['Close']),
                '거래대금(억)': amount_eok,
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
                result_dict = {
                    '시장': market, '종목코드': code, '종목명': name,
                    '현재가': int(today['Close']),
                    '거래대금(억)': amount_eok,
                    '누적하락_카운트': f"{count}번째 (녹색캔들)",
                    '하락시작대비(%)': drop_pct
                }

        if result_dict is None:
            return None

        if check_cons:
            cons_info = check_naver_consensus(
                code,
                target_y1_pct=g_y1,
                target_y2_pct=g_y2,
                allow_turnaround=allow_turn
            )
            if cons_info is None:
                return None
            result_dict.update(cons_info)

        return result_dict

    except Exception:
        return None

# ---------------------------------------------------------
# 네이버 증권 스타일 차트 생성 함수
# ---------------------------------------------------------
@st.cache_data(ttl=600)
def get_chart_data(code):
    return fetch_daily_ohlcv(code, count=5000)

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

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25]
    )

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

    for period, col_name, color in ma_configs:
        if df_plot[col_name].notna().any():
            fig.add_trace(go.Scatter(
                x=x_dates,
                y=df_plot[col_name],
                mode='lines',
                line=dict(color=color, width=1.6),
                name=f'{period}'
            ), row=1, col=1)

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

    fig.update_xaxes(type='category', nticks=6, fixedrange=True, showgrid=True, gridcolor='#2A2E39')
    fig.update_yaxes(tickformat=",d", fixedrange=True, showgrid=True, gridcolor='#2A2E39', side='right', row=1, col=1)
    fig.update_yaxes(tickformat=",d", fixedrange=True, showgrid=False, side='right', row=2, col=1)

    return fig

# ---------------------------------------------------------
# 네이버 차트 스타일 팝업 함수 (@st.dialog)
# ---------------------------------------------------------
@st.dialog("📊 상세 차트 및 컨센서스", width="large")
def show_chart_popup(stock_name, stock_code):
    code_str = str(stock_code).zfill(6)
    with st.spinner("차트 데이터를 불러오는 중입니다..."):
        df_chart_raw = get_chart_data(code_str)

    if df_chart_raw is not None and not df_chart_raw.empty:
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
                    {stock_name} <span style="font-size:14px; color:#9E9E9E;">({code_str})</span>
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

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            st.link_button(
                "📈 네이버 차트 페이지",
                make_naver_url("web_chart", code_str),
                use_container_width=True
            )
        with col_btn2:
            st.link_button(
                "💰 네이버 컨센서스 보기",
                make_naver_url("web_cons", code_str),
                use_container_width=True
            )
    else:
        st.error("차트 데이터를 불러오지 못했습니다.")

# ---------------------------------------------------------
# 시장별 결과 렌더링 헬퍼 함수 (탭 간 체크박스 충돌 방지)
# ---------------------------------------------------------
def render_market_section(df_sub, key_prefix):
    if df_sub.empty:
        st.info("해당 시장에서 조건에 일치하는 종목이 없습니다.")
        return None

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

    current_sel = None
    if selected_option != stock_options[0]:
        sel_idx = stock_options.index(selected_option) - 1
        current_sel = (df_sub.iloc[sel_idx]['종목명'], df_sub.iloc[sel_idx]['종목코드'])
    elif event.selection.rows:
        sel_idx = event.selection.rows[0]
        current_sel = (df_sub.iloc[sel_idx]['종목명'], df_sub.iloc[sel_idx]['종목코드'])

    prev_sel = st.session_state['prev_selections'].get(key_prefix)
    st.session_state['prev_selections'][key_prefix] = current_sel

    # 이 탭에서 직전과 다른 종목이 새롭게 선택되었을 때만 반환
    if current_sel is not None and current_sel != prev_sel:
        return current_sel

    return None

# ---------------------------------------------------------
# 실행 버튼 및 실시간 로딩바 스캔 로직
# ---------------------------------------------------------
if st.button("🚀 전 종목 스캔 시작", use_container_width=True):
    st.session_state['prev_selections'] = {"all": None, "kospi": None, "kosdaq": None}

    with st.spinner("🔄 전 종목 목록 및 거래대금을 불러오는 중입니다..."):
        df_stocks = get_krx_stocks()

    if df_stocks.empty:
        st.error("전 종목 목록을 불러오지 못했습니다. 인터넷 연결을 확인해 주세요.")
    else:
        df_target = df_stocks[df_stocks['AmountEok'] >= float(min_amount)].copy()
        total_count = len(df_target)

        if total_count == 0:
            st.warning(f"일 거래대금 {min_amount:,}억 원 이상인 종목이 없습니다.")
        else:
            progress_box = st.container(border=True)
            with progress_box:
                status_header = st.empty()
                progress_bar = st.progress(0)

            bar_count = 1000 if pattern.startswith("3.") else 350
            records = df_target.to_dict('records')
            temp_results = []

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        analyze_stock, rec, pattern, float(min_amount),
                        bar_count, price_basis, effective_consensus,
                        min_growth_y1, min_growth_y2, include_turnaround
                    )
                    for rec in records
                ]

                completed = 0
                for future in as_completed(futures):
                    completed += 1
                    if completed % 5 == 0 or completed == total_count:
                        ratio = min(completed / total_count, 1.0)
                        status_header.markdown(f"### ⏳ 패턴 및 컨센서스 스캔 진행 중... **{ratio * 100:.1f}%**")
                        progress_bar.progress(ratio, text=f"{completed:,} / {total_count:,} 종목 분석 완료")

                    res = future.result()
                    if res is not None:
                        temp_results.append(res)

            progress_box.empty()

            st.session_state['scan_info'] = {
                'pattern': pattern,
                'min_amount': min_amount,
                'price_basis': price_basis if pattern.startswith("3.") else None,
                'use_consensus': effective_consensus,
                'min_growth_y1': min_growth_y1,
                'min_growth_y2': min_growth_y2,
                'include_turnaround': include_turnaround,
                'total_scanned': total_count,
                'scan_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

            if temp_results:
                st.session_state['scan_results'] = pd.DataFrame(temp_results).sort_values(by='거래대금(억)', ascending=False).reset_index(drop=True)
            else:
                st.session_state['scan_results'] = pd.DataFrame()

# ---------------------------------------------------------
# 결과 출력 및 팝업 차트 호출
# ---------------------------------------------------------
if st.session_state['scan_results'] is not None:
    result_df = st.session_state['scan_results']
    info = st.session_state['scan_info']

    if info:
        cond_details = f"**🔍 적용된 검색 조건** ({info['scan_time']} 기준 / 거래대금 조건 통과 {info['total_scanned']:,}종목 스캔)\n"
        cond_details += f"- **선택 패턴:** {info['pattern']}\n"
        cond_details += f"- **최소 거래대금:** {info['min_amount']:,}억 원 이상"
        if info['price_basis']:
            cond_details += f"\n- **하락 갱신 기준:** {info['price_basis']}"
        if info.get('use_consensus'):
            turn_txt = " (적자→흑자전환 포함)" if info.get('include_turnaround') else " (흑자 기업만)"
            g1_val = info.get('min_growth_y1', 50)
            g2_val = info.get('min_growth_y2', 100)
            cond_details += f"\n- **컨센서스 조건:** 올해 대비 내년 영업이익 +{g1_val}%↑ 또는 내후년 +{g2_val}%↑{turn_txt}"
        st.info(cond_details)

    if not result_df.empty:
        kospi_df = result_df[result_df['시장'] == 'KOSPI']
        kosdaq_df = result_df[result_df['시장'] == 'KOSDAQ']

        st.success(
            f"✅ 총 **{len(result_df)}개** 종목 포착 "
            f"(🔵 코스피 **{len(kospi_df)}개** / 🔴 코스닥 **{len(kosdaq_df)}개**)"
        )

        tab_all, tab_kospi, tab_kosdaq = st.tabs([
            f"📋 전체 ({len(result_df)})",
            f"🔵 코스피 ({len(kospi_df)})",
            f"🔴 코스닥 ({len(kosdaq_df)})"
        ])

        newly_selected = None

        with tab_all:
            sel_all = render_market_section(result_df, "all")
            if sel_all:
                newly_selected = sel_all

        with tab_kospi:
            sel_kp = render_market_section(kospi_df, "kospi")
            if sel_kp:
                newly_selected = sel_kp

        with tab_kosdaq:
            sel_kd = render_market_section(kosdaq_df, "kosdaq")
            if sel_kd:
                newly_selected = sel_kd

        if newly_selected:
            show_chart_popup(newly_selected[0], newly_selected[1])
    else:
        st.warning("조건에 일치하는 종목이 없습니다. 왼쪽 사이드바에서 조건을 조정해 보세요.")
