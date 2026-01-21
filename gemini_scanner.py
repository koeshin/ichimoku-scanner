import yfinance as yf
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
import concurrent.futures
import plotly.graph_objects as go

# ==========================================
# 1. 데이터 수집 (S&P 500 & 시총 필터)
# ==========================================
def get_sp500_tickers():
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, headers=headers)
        df_list = pd.read_html(response.text)
        return df_list[0]['Symbol'].str.replace('.', '-', regex=False).tolist()
    except:
        return []

def fetch_market_cap(ticker):
    try:
        info = yf.Ticker(ticker).info
        return (ticker, info.get('marketCap', 0))
    except:
        return (ticker, 0)

def get_dynamic_targets(all_tickers):
    print(f"전체 시장 분석 중... (대상: {len(all_tickers)}개)")
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        results = list(tqdm(executor.map(fetch_market_cap, all_tickers), total=len(all_tickers)))
    
    df = pd.DataFrame(results, columns=['Ticker', 'MarketCap'])
    threshold = df[df['MarketCap'] > 0]['MarketCap'].median()
    # 상위 60% 대상 스캔
    return df[df['MarketCap'] >= threshold * 0.8].sort_values(by='MarketCap', ascending=False)

# ==========================================
# 2. [핵심] 3가지 패턴 정밀 분석 로직
# ==========================================
def analyze_advanced_patterns(df):
    if len(df) < 120: return None
    
    # --- 지표 계산 ---
    h9 = df['High'].rolling(9).max(); l9 = df['Low'].rolling(9).min()
    tenkan = (h9 + l9) / 2
    h26 = df['High'].rolling(26).max(); l26 = df['Low'].rolling(26).min()
    kijun = (h26 + l26) / 2
    
    # 선행스팬 (현재 시점으로 가져옴)
    span_a = ((tenkan + kijun) / 2).shift(26)
    h52 = df['High'].rolling(52).max(); l52 = df['Low'].rolling(52).min()
    span_b = ((h52 + l52) / 2).shift(26)
    
    # 구름대 상단/하단
    kumo_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    kumo_bottom = pd.concat([span_a, span_b], axis=1).min(axis=1)
    
    # 현재 데이터
    curr_idx = -1
    prev_idx = -2
    curr_price = df['Close'].iloc[curr_idx]
    curr_low = df['Low'].iloc[curr_idx]
    curr_cloud_top = kumo_top.iloc[curr_idx]
    
    # Span A, B 값 (현재 시점)
    curr_span_a = span_a.iloc[curr_idx]
    curr_span_b = span_b.iloc[curr_idx]
    
    detected_patterns = []

    # ---------------------------------------------------------
    # 패턴 1. 🛡️ 양운 지지 (Green Cloud Support Bounce)
    # ---------------------------------------------------------
    # 조건: 1) 현재가가 구름대 위에 있음 2) 구름이 양운(A>B) 3) 저가가 구름대 상단을 터치
    
    is_above_cloud = curr_price > curr_cloud_top
    is_green_cloud = curr_span_a >= curr_span_b # 양운
    
    # 터치 조건: 저가(Low)가 구름대 상단보다 낮거나, 구름대 상단 위 1% 이내로 근접
    touch_margin = curr_cloud_top * 1.01 
    has_touched = (curr_low <= touch_margin) and (curr_low >= curr_cloud_top * 0.98) # 살짝 깼다 온것도 포함
    
    if is_above_cloud and is_green_cloud and has_touched:
        # 추가 확인: 어제도 구름 위에 있었나? (갑자기 뚫고 내려온 하락추세가 아닌지 확인)
        if df['Close'].iloc[prev_idx] > kumo_top.iloc[prev_idx]:
            detected_patterns.append("🛡️양운지지(매수기회)")

    # ---------------------------------------------------------
    # 패턴 2. 🌪️ 변곡점 돌파 (Twist Breakout)
    # ---------------------------------------------------------
    # 조건: 1) 최근 3일 내 돌파 발생 2) 돌파 시점에 구름대가 얇거나 교차함(음->양)
    
    recent_breakout = False
    breakout_idx = -1
    
    for i in range(3): # 최근 3일 확인
        c_idx = -1 - i
        p_idx = -1 - i - 1
        if (df['Close'].iloc[p_idx] <= kumo_top.iloc[p_idx]) and (df['Close'].iloc[c_idx] > kumo_top.iloc[c_idx]):
            recent_breakout = True
            breakout_idx = c_idx
            break
            
    if recent_breakout:
        # 돌파 당시의 Span A, B 확인
        bk_span_a = span_a.iloc[breakout_idx]
        bk_span_b = span_b.iloc[breakout_idx]
        
        # 구름대 두께 (가격 대비 비율)
        cloud_thickness_pct = abs(bk_span_a - bk_span_b) / df['Close'].iloc[breakout_idx]
        
        # 음운(B>A)에서 양운(A>B)으로 바뀌는 순간인가? (교차 확인)
        # 돌파 시점 기준 전후 5일 내에 교차가 있는지 확인
        is_twisting = False
        start_check = breakout_idx - 2
        end_check = min(breakout_idx + 3, -1) # 인덱스 에러 방지
        
        # 간단하게: 돌파 시점에 구름이 매우 얇으면(0.5% 미만) 변곡점으로 간주
        if cloud_thickness_pct < 0.005:
            is_twisting = True
        
        # 혹은 전날엔 음운, 오늘(돌파날)은 양운
        elif (span_b.iloc[breakout_idx-1] > span_a.iloc[breakout_idx-1]) and (span_a.iloc[breakout_idx] >= span_b.iloc[breakout_idx]):
            is_twisting = True
            
        if is_twisting:
             detected_patterns.append("🌪️변곡점돌파(급소)")
        else:
            # 변곡점은 아니지만 그냥 돌파인 경우 (잠수 돌파 체크를 위해 패스하거나 기록)
            pass

    # ---------------------------------------------------------
    # 패턴 3. 🤿 잠수 돌파 (Deep Breakout) - 기존 로직 유지
    # ---------------------------------------------------------
    if recent_breakout and "🌪️변곡점돌파(급소)" not in detected_patterns:
        # 구름대 아래 얼마나 있었나?
        submerged_days = 0
        chk_start = breakout_idx - 1
        for j in range(150):
            if df['Close'].iloc[chk_start - j] <= kumo_top.iloc[chk_start - j]:
                submerged_days += 1
            else:
                break
        
        if submerged_days >= 20: # 최소 20일 이상 잠수탄 놈만
            detected_patterns.append(f"🤿잠수돌파({submerged_days}일응축)")

    if not detected_patterns:
        return None
        
    return ", ".join(detected_patterns)

# ==========================================
# 3. 차트 시각화 (업그레이드: 지지/저항 명확화)
# ==========================================
def show_colored_chart(ticker):
    print(f"\n🎨 [{ticker}] 정밀 차트 생성 중...")
    df = yf.Ticker(ticker).history(period="1y")
    
    h9 = df['High'].rolling(9).max(); l9 = df['Low'].rolling(9).min()
    tenkan = (h9 + l9) / 2
    h26 = df['High'].rolling(26).max(); l26 = df['Low'].rolling(26).min()
    kijun = (h26 + l26) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    h52 = df['High'].rolling(52).max(); l52 = df['Low'].rolling(52).min()
    span_b = ((h52 + l52) / 2).shift(26)
    chikou = df['Close'].shift(-26)
    
    plot_df = df.iloc[-180:].copy()
    p_span_a = span_a.iloc[-180:]
    p_span_b = span_b.iloc[-180:]
    
    fig = go.Figure()

    # 캔들
    fig.add_trace(go.Candlestick(x=plot_df.index, open=plot_df['Open'], high=plot_df['High'],
                                 low=plot_df['Low'], close=plot_df['Close'], name='Price'))
    
    # 전환선/기준선
    fig.add_trace(go.Scatter(x=plot_df.index, y=tenkan.iloc[-180:], line=dict(color='orange', width=1), name='전환선'))
    fig.add_trace(go.Scatter(x=plot_df.index, y=kijun.iloc[-180:], line=dict(color='blue', width=1), name='기준선'))
    
    # 후행스팬
    fig.add_trace(go.Scatter(x=plot_df.index, y=chikou.iloc[-180:], line=dict(color='lime', width=2, dash='dot'), name='후행스팬'))

    # 양운 (초록)
    green_y = np.where(p_span_a >= p_span_b, p_span_a, p_span_b)
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=green_y,
        fill=None, mode='lines', line=dict(width=0), showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=p_span_b,
        fill='tonexty', fillcolor='rgba(0, 255, 0, 0.15)', # 양운 채우기
        line=dict(width=0), name='양운(Support)', hoverinfo='skip'
    ))

    # 음운 (빨강) - 겹쳐서 그리기 트릭
    red_y = np.where(p_span_b > p_span_a, p_span_b, p_span_a)
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=p_span_a, # base
        line=dict(width=0), showlegend=False, hoverinfo='skip'
    ))
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=red_y,
        fill='tonexty', fillcolor='rgba(255, 0, 0, 0.15)', # 음운 채우기
        line=dict(width=0), name='음운(Resist)', hoverinfo='skip'
    ))

    fig.update_layout(title=f'{ticker} Advanced Ichimoku Chart', template='plotly_dark', height=700, xaxis_rangeslider_visible=False)
    fig.show()

# ==========================================
# 4. 메인 실행
# ==========================================
def main():
    all_tickers = get_sp500_tickers()
    if not all_tickers: return

    target_df = get_dynamic_targets(all_tickers)
    print('targe len:',target_df)
    scan_list = target_df['Ticker'].tolist()
    
    results = []
    print(f"\n🚀 [Pattern Scanner] 변곡점 돌파 & 양운 지지 종목 탐색 중...")
    
    for ticker in tqdm(scan_list):
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period="2y")
            if df.empty: continue
            
            pattern_msg = analyze_advanced_patterns(df)
            
            if pattern_msg:
                cap = target_df.loc[target_df['Ticker'] == ticker, 'MarketCap'].values[0]
                results.append({
                    'Ticker': ticker,
                    'MarketCap(B)': round(cap / 1_000_000_000, 2),
                    'Price': round(df['Close'].iloc[-1], 2),
                    'Pattern Type': pattern_msg
                })
        except:
            continue

    if results:
        res_df = pd.DataFrame(results).sort_values(by='MarketCap(B)', ascending=False)
        
        print("\n" + "="*80)
        print(f" 🔥 [포착된 종목] 총 {len(res_df)}개 발견")
        print("="*80)
        pd.set_option('display.max_colwidth', None)
        print(res_df.to_string(index=False))
        
        while True:
            target = input("\n🔎 차트를 확인할 티커 (종료: q): ").strip().upper()
            if target == 'Q': break
            if target: show_colored_chart(target)
    else:
        print("해당 패턴을 보이는 종목이 없습니다.")

if __name__ == "__main__":
    main()