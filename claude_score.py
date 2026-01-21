import yfinance as yf
import pandas as pd
import numpy as np
import requests
from tqdm import tqdm
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. 데이터 수집 (S&P 500 전체)
# ==========================================
def get_sp500_tickers():
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, headers=headers)
        df_list = pd.read_html(response.text)
        tickers = df_list[0]['Symbol'].str.replace('.', '-', regex=False).tolist()
        print(f"✅ S&P 500 티커 수집 완료: {len(tickers)}개")
        return tickers
    except Exception as e:
        print(f"❌ 티커 수집 실패: {e}")
        return []

# ==========================================
# 2. 일목균형표 신호 탐지 (점수 기반)
# ==========================================
def analyze_recent_signals(df, lookback_days=30, min_score=60):
    """
    최근 N일 이내에 발생한 모든 신호를 탐지
    
    Args:
        lookback_days: 검색할 기간 (기본 30일)
        min_score: 최소 점수 (기본 60점)
    """
    if len(df) < 120: return None
    
    # --- 일목균형표 계산 ---
    h9 = df['High'].rolling(9).max(); l9 = df['Low'].rolling(9).min()
    tenkan = (h9 + l9) / 2

    h26 = df['High'].rolling(26).max(); l26 = df['Low'].rolling(26).min()
    kijun = (h26 + l26) / 2

    span_a = ((tenkan + kijun) / 2).shift(26)
    
    h52 = df['High'].rolling(52).max(); l52 = df['Low'].rolling(52).min()
    span_b = ((h52 + l52) / 2).shift(26)
    
    # --- 거래량 이동평균 ---
    vol_ma20 = df['Volume'].rolling(20).mean()
    
    # 최근 N일 이내 신호들을 모두 저장
    all_signals = []
    
    for i in range(lookback_days):
        curr_idx = -1 - i       
        prev_idx = -1 - i - 1
        
        if i == 0: day_str = "오늘"
        else: day_str = f"{i}일전"
        
        # 현재값 추출
        curr_close = df['Close'].iloc[curr_idx]
        curr_vol = df['Volume'].iloc[curr_idx]
        prev_close = df['Close'].iloc[prev_idx]
        
        curr_kumo_top = max(span_a.iloc[curr_idx], span_b.iloc[curr_idx])
        curr_kumo_bot = min(span_a.iloc[curr_idx], span_b.iloc[curr_idx])
        prev_kumo_top = max(span_a.iloc[prev_idx], span_b.iloc[prev_idx])
        
        curr_tk = tenkan.iloc[curr_idx]
        curr_kj = kijun.iloc[curr_idx]
        prev_tk = tenkan.iloc[prev_idx]
        prev_kj = kijun.iloc[prev_idx]
        
        curr_vol_ma = vol_ma20.iloc[curr_idx]
        
        # ============================================
        # 신호 강도 점수 계산
        # ============================================
        score = 0
        reasons = []
        
        # [1] 구름대 돌파 (30점)
        if prev_close <= prev_kumo_top and curr_close > curr_kumo_top:
            kumo_thickness = (curr_kumo_top - curr_kumo_bot) / curr_close
            
            if kumo_thickness > 0.01:
                score += 30
                reasons.append(f"☁️구름돌파(두께{kumo_thickness*100:.1f}%)")
            elif kumo_thickness > 0.005:
                score += 20
                reasons.append(f"☁️구름돌파(얇음)")
            else:
                score += 15
                reasons.append(f"☁️구름돌파(매우얇음)")
        
        # [2] TK 골든크로스 (25점)
        if prev_tk <= prev_kj and curr_tk > curr_kj:
            if curr_idx-5 >= -len(df):
                kj_slope = (curr_kj - kijun.iloc[curr_idx-5]) / kijun.iloc[curr_idx-5]
                
                if kj_slope > 0.02:
                    score += 25
                    reasons.append("⚔️TK크로스(강세)")
                elif kj_slope > 0:
                    score += 20
                    reasons.append("⚔️TK크로스(상승)")
                else:
                    score += 15
                    reasons.append("⚔️TK크로스(횡보)")
        
        # [3] 후행스팬 돌파 (20점)
        if curr_idx - 26 >= -len(df):
            price_then = curr_close
            prev_price = prev_close
            target_high = df['High'].iloc[curr_idx - 26]
            target_high_prev = df['High'].iloc[prev_idx - 26]
            
            if prev_price <= target_high_prev and price_then > target_high:
                score += 20
                reasons.append("🔙후행스팬돌파")
        
        # [4] 거래량 급증 (15점)
        if curr_vol > curr_vol_ma * 1.5:
            vol_surge = (curr_vol / curr_vol_ma - 1) * 100
            score += 15
            reasons.append(f"📊거래량급증(+{vol_surge:.0f}%)")
        elif curr_vol > curr_vol_ma * 1.2:
            score += 10
            reasons.append(f"📊거래량증가(+{((curr_vol/curr_vol_ma-1)*100):.0f}%)")
        
        # [5] 3역전 완성 보너스 (10점)
        is_above_cloud = curr_close > curr_kumo_top
        is_tk_golden = curr_tk > curr_kj
        is_chikou_above = False
        if curr_idx - 26 >= -len(df):
            is_chikou_above = curr_close > df['Close'].iloc[curr_idx - 26]
        
        if is_above_cloud and is_tk_golden and is_chikou_above:
            score += 10
            reasons.append("🎯3역전완성")
        
        # [6] 양운 형성 중 (5점)
        if span_a.iloc[curr_idx] > span_b.iloc[curr_idx]:
            score += 5
            reasons.append("💚양운")
        
        # 최소 점수 이상이면 기록
        if score >= min_score:
            all_signals.append({
                'day': day_str,
                'days_ago': i,
                'score': score,
                'reasons': ', '.join(reasons),
                'price': curr_close
            })
    
    # ============================================
    # 현재 상태 평가
    # ============================================
    curr_close = df['Close'].iloc[-1]
    curr_kumo_top = max(span_a.iloc[-1], span_b.iloc[-1])
    curr_tk = tenkan.iloc[-1]
    curr_kj = kijun.iloc[-1]
    
    current_status = []
    if curr_close > curr_kumo_top:
        current_status.append("구름위")
    elif curr_close < min(span_a.iloc[-1], span_b.iloc[-1]):
        current_status.append("구름아래")
    else:
        current_status.append("구름안")
    
    if curr_tk > curr_kj:
        gap = ((curr_tk / curr_kj - 1) * 100)
        current_status.append(f"TK긍정({gap:.1f}%)")
    else:
        current_status.append("TK부정")
    
    if span_a.iloc[-1] > span_b.iloc[-1]:
        current_status.append("양운")
    else:
        current_status.append("음운")
    
    # 신호가 없으면 None 반환
    if not all_signals:
        return None
    
    # 가장 최근 & 최고 점수 신호 찾기
    most_recent = all_signals[0]
    highest_score = max(all_signals, key=lambda x: x['score'])
    
    return {
        'SignalCount': len(all_signals),
        'MostRecent': f"{most_recent['day']}({most_recent['score']}점)",
        'HighestScore': f"{highest_score['day']}({highest_score['score']}점)",
        'AllSignals': all_signals,
        'CurrentStatus': '/'.join(current_status),
        'MaxScore': highest_score['score']
    }

# ==========================================
# 3. 상세 차트 시각화
# ==========================================
def show_detailed_chart(ticker, signal_data):
    print(f"\n🎨 [{ticker}] 상세 차트 생성 중...")
    df = yf.Ticker(ticker).history(period="1y")
    
    # 지표 계산
    h9 = df['High'].rolling(9).max(); l9 = df['Low'].rolling(9).min()
    tenkan = (h9 + l9) / 2
    
    h26 = df['High'].rolling(26).max(); l26 = df['Low'].rolling(26).min()
    kijun = (h26 + l26) / 2
    
    span_a = ((tenkan + kijun) / 2).shift(26)
    
    h52 = df['High'].rolling(52).max(); l52 = df['Low'].rolling(52).min()
    span_b = ((h52 + l52) / 2).shift(26)
    
    chikou = df['Close'].shift(-26)
    vol_ma20 = df['Volume'].rolling(20).mean()
    
    # 최근 150일
    plot_df = df.iloc[-150:].copy()
    p_span_a = span_a.iloc[-150:]
    p_span_b = span_b.iloc[-150:]
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.03, 
                        row_heights=[0.7, 0.3],
                        subplot_titles=('Price & Ichimoku', 'Volume'))

    # 1. 캔들
    fig.add_trace(go.Candlestick(
        x=plot_df.index, 
        open=plot_df['Open'], 
        high=plot_df['High'],
        low=plot_df['Low'], 
        close=plot_df['Close'], 
        name='Price'
    ), row=1, col=1)
    
    # 2. 전환선/기준선
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=tenkan.iloc[-150:], 
        line=dict(color='orange', width=1.5), 
        name='전환선(9)'
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=kijun.iloc[-150:], 
        line=dict(color='blue', width=1.5), 
        name='기준선(26)'
    ), row=1, col=1)
    
    # 3. 후행스팬
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=chikou.iloc[-150:], 
        line=dict(color='lime', width=2, dash='dot'), 
        name='후행스팬'
    ), row=1, col=1)

    # 4. 구름대
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=p_span_a,
        line=dict(color='rgba(0,255,0,0.3)', width=1),
        name='선행A'
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=p_span_b,
        fill='tonexty',
        fillcolor='rgba(0,255,0,0.2)',
        line=dict(color='rgba(255,0,0,0.3)', width=1),
        name='선행B'
    ), row=1, col=1)
    
    # 5. 신호 발생 지점 마킹
    if signal_data and 'AllSignals' in signal_data:
        for sig in signal_data['AllSignals']:
            days_ago = sig['days_ago']
            sig_idx = -1 - days_ago
            if sig_idx >= -len(plot_df):
                plot_idx = len(plot_df) + sig_idx
                sig_date = plot_df.index[plot_idx]
                sig_price = plot_df['High'].iloc[plot_idx] * 1.02
                
                fig.add_annotation(
                    x=sig_date, y=sig_price,
                    text=f"⭐{sig['score']}점",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor='yellow',
                    font=dict(size=10, color='yellow'),
                    row=1, col=1
                )
    
    # 6. 거래량
    colors = ['red' if plot_df['Close'].iloc[i] < plot_df['Open'].iloc[i] else 'green' 
              for i in range(len(plot_df))]
    
    fig.add_trace(go.Bar(
        x=plot_df.index, 
        y=plot_df['Volume'],
        marker_color=colors,
        name='Volume',
        showlegend=False
    ), row=2, col=1)
    
    fig.add_trace(go.Scatter(
        x=plot_df.index, 
        y=vol_ma20.iloc[-150:],
        line=dict(color='yellow', width=1),
        name='Volume MA20'
    ), row=2, col=1)

    fig.update_layout(
        title=f'{ticker} - Signals: {signal_data["SignalCount"]}개 | Status: {signal_data["CurrentStatus"]}',
        template='plotly_dark', 
        height=900, 
        xaxis_rangeslider_visible=False,
        hovermode='x unified'
    )
    
    fig.show()

# ==========================================
# 4. 메인 실행
# ==========================================
def main():
    # 사용자 설정
    print("\n" + "="*60)
    print(" 일목균형표 스캐너 (S&P 500 전수 조사)")
    print("="*60)
    
    lookback = input("\n📅 검색 기간 입력 (기본 30일): ").strip()
    lookback_days = int(lookback) if lookback else 30
    
    min_score_input = input("🎯 최소 점수 (기본 60점, 높을수록 엄격): ").strip()
    min_score = int(min_score_input) if min_score_input else 60
    
    print(f"\n✅ 설정: 최근 {lookback_days}일, 최소 {min_score}점 이상 신호 탐지\n")
    
    # S&P 500 전체 가져오기
    all_tickers = get_sp500_tickers()
    if not all_tickers: 
        print("❌ 티커를 가져올 수 없습니다.")
        return
    
    results = []
    print(f"\n⏳ 스캔 중... (대상: {len(all_tickers)}개)\n")
    
    for ticker in tqdm(all_tickers):
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period="1y")
            if df.empty: continue
            
            res = analyze_recent_signals(df, lookback_days, min_score)
            
            if res:
                results.append({
                    'Ticker': ticker,
                    'SignalCount': res['SignalCount'],
                    'MostRecent': res['MostRecent'],
                    'HighestScore': res['HighestScore'],
                    'CurrentStatus': res['CurrentStatus'],
                    'Price': round(df['Close'].iloc[-1], 2),
                    '_signal_data': res  # 차트용 내부 데이터
                })
        except Exception as e:
            continue

    if results:
        res_df = pd.DataFrame(results)
        display_df = res_df.drop(columns=['_signal_data'])
        display_df = display_df.sort_values(by='SignalCount', ascending=False)
        
        pd.set_option('display.max_colwidth', None)
        pd.set_option('display.max_rows', None)
        pd.set_option('display.width', 250)
        
        print("\n" + "="*130)
        print(f" 🎯 탐지 완료: 최근 {lookback_days}일 이내 신호 발생 종목 ({len(display_df)}개)")
        print("="*130)
        print("\n📊 점수 기준:")
        print("   90점 이상: 🔥 매우 강함 | 70-89점: ⭐ 강함 | 60-69점: ⚠️ 주의")
        print(f"\n💡 SignalCount: 기간 내 {min_score}점 이상 신호 발생 횟수")
        print("="*130 + "\n")
        print(display_df.to_string(index=False))
        
        # 상세 정보 출력
        print("\n" + "="*130)
        print(" 📋 각 종목별 상세 신호 내역 (상위 20개)")
        print("="*130)
        
        for _, row in res_df.head(20).iterrows():
            ticker = row['Ticker']
            sig_data = row['_signal_data']
            print(f"\n[{ticker}] - 총 {sig_data['SignalCount']}개 신호 | {sig_data['CurrentStatus']}")
            for sig in sig_data['AllSignals']:
                print(f"  • {sig['day']:8s} ({sig['score']:3d}점) - {sig['reasons']}")
        
        print("\n" + "="*130 + "\n")
        
        # 차트 보기
        while True:
            target = input("🔎 차트를 확인할 티커 (종료: q): ").strip().upper()
            if target == 'Q': break
            if target:
                match = res_df[res_df['Ticker'] == target]
                if not match.empty:
                    show_detailed_chart(target, match.iloc[0]['_signal_data'])
                else:
                    print(f"❌ {target}는 결과에 없습니다.")
    else:
        print(f"\n❌ 최근 {lookback_days}일 이내 {min_score}점 이상 신호가 없습니다.")
        print("💡 검색 기간을 늘리거나 최소 점수를 낮춰보세요.")

if __name__ == "__main__":
    main()