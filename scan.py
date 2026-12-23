import streamlit as st
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="나만의 주식 패턴 스캐너", layout="wide")
st.title("📈 나만의 차트 패턴 종목 발굴기")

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

# 패턴 3번 전용 세부 옵션 (종가 기준 vs 저가 기준 선택)
price_basis = "종가(Close)"
if pattern.startswith("3."):
    price_basis = st.sidebar.radio(
        "하락 갱신 비교 기준",
        ["종가(Close)", "저가(Low)"],
        help="이전 하락 캔들의 종가보다 낮으면 카운트할지, 저가보다 낮으면 카운트할지 선택합니다."
    )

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
            ref_price = None     # 직전 카운트된 하락 캔들의 기준 가격
            start_price = None   # 하락 시작 전 고점 가격
            
            for i in range(4, len(df_month)):
                row_m = df_month.iloc[i]
                ma5 = row_m['MA5']
                curr_val = row_m[col]
                
                # 월봉 종가가 5이평선 위로 올라타면 하락 추세 종료 -> 카운트 리셋
                if row_m['Close'] > ma5:
                    count = 0
                    ref_price = None
                    start_price = None
                    continue
                
                # 월봉 5선 아래로 바디를 준 첫 번째 하락 캔들 포착
                if count == 0:
                    # 시가나 종가가 5선 아래로 내려온 음봉(또는 하락 캔들)에서 시작
                    if row_m['Close'] < ma5 and row_m['Close'] < row_m['Open']:
                        count = 1
                        ref_price = curr_val
                        start_price = df_month.iloc[i - 1]['Close']
                else:
                    # 중간에 양봉이 있더라도 무시하고, 직전 카운트된 기준 가격보다 더 낮아지면 카운트 증가
                    if curr_val < ref_price:
                        count += 1
                        ref_price = curr_val
                        
            # 현재(가장 최근 월봉) 기준 누적 카운트가 9 이상이고, 이번 달에도 저점을 낮췄거나 유지 중인 경우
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

# 실행 버튼
if st.button("🚀 전 종목 스캔 시작"):
    df_stocks = get_krx_stocks()
    total_count = len(df_stocks)
    
    # 패턴 3(월봉)은 중간 양봉 포함 9단계 하락을 충분히 잡기 위해 약 4년치 조회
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
                
    st.success(f"✅ 스캔 완료! 총 {len(results)}개 종목이 포착되었습니다.")
    
    if results:
        result_df = pd.DataFrame(results).sort_values(by='거래대금(억)', ascending=False)
        st.dataframe(result_df, use_container_width=True)
        
        csv_data = result_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
        st.download_button(
            label="📥 검색 결과 엑셀(CSV) 다운로드",
            data=csv_data,
            file_name=f"stock_scan_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    else:
        st.warning("조건에 일치하는 종목이 없습니다. 왼쪽 사이드바에서 조건을 조정해 보세요.")
