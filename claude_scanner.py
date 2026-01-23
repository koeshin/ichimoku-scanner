import yfinance as yf
import pandas as pd
import numpy as np
import requests
from tqdm import tqdm
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. S&P 500 티커 수집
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
# 2. 양운 눌림목 매수 신호 탐지
# ==========================================
def find_buy_signals(df, lookback_days=5):
    """
    양운 상태에서의 매수 신호 탐지
    
    전제조건: 양운 (선행스팬A > 선행스팬B)
    
    매수 신호:
    1. 구름대 하단 터치: 1~5일전 종가가 구름 아래 → 오늘 고가/종가가 구름 터치/진입
    2. 구름대 내부 눌림목: 1~5일전 종가가 구름 안 → 오늘 종가/저가가 구름 안으로
    3. TK 골든크로스
    4. 구름대 위 눌림목: 1~5일전 종가/저가가 구름 위 → 오늘 종가/저가가 구름 터치/진입
    5. 거래량 증가 (5일 평균 대비 20% 이상)
    """
    if len(df) < 120: return None
    
    # 일목균형표 계산
    h9 = df['High'].rolling(9).max(); l9 = df['Low'].rolling(9).min()
    tenkan = (h9 + l9) / 2

    h26 = df['High'].rolling(26).max(); l26 = df['Low'].rolling(26).min()
    kijun = (h26 + l26) / 2

    span_a = ((tenkan + kijun) / 2).shift(26)
    h52 = df['High'].rolling(52).max(); l52 = df['Low'].rolling(52).min()
    span_b = ((h52 + l52) / 2).shift(26)
    
    vol_ma5 = df['Volume'].rolling(5).mean()
    
    # 현재 양운 체크
    curr_span_a = span_a.iloc[-1]
    curr_span_b = span_b.iloc[-1]
    
    if pd.isna(curr_span_a) or pd.isna(curr_span_b):
        return None
    
    is_bullish_kumo = curr_span_a > curr_span_b
    
    if not is_bullish_kumo:
        return None  # 양운이 아니면 스킵
    
    buy_points = []
    
    # 오늘 데이터
    today_idx = -1
    today_close = df['Close'].iloc[today_idx]
    today_high = df['High'].iloc[today_idx]
    today_low = df['Low'].iloc[today_idx]
    today_volume = df['Volume'].iloc[today_idx]
    today_vol_avg = vol_ma5.iloc[today_idx]
    
    today_kumo_top = max(span_a.iloc[today_idx], span_b.iloc[today_idx])
    today_kumo_bot = min(span_a.iloc[today_idx], span_b.iloc[today_idx])
    
    today_tk = tenkan.iloc[today_idx]
    today_kj = kijun.iloc[today_idx]
    
    # 거래량 증가 여부
    volume_surge = today_volume > today_vol_avg * 1.2 if today_vol_avg > 0 else False
    vol_increase_pct = ((today_volume / today_vol_avg - 1) * 100) if today_vol_avg > 0 else 0
    
    signals = []
    signal_types = []
    max_priority = 0
    
    # 1~5일 전 체크
    for days_ago in range(1, lookback_days + 1):
        past_idx = today_idx - days_ago
        if past_idx < -len(df): continue
        
        past_close = df['Close'].iloc[past_idx]
        past_high = df['High'].iloc[past_idx]
        past_low = df['Low'].iloc[past_idx]
        
        past_kumo_top = max(span_a.iloc[past_idx], span_b.iloc[past_idx])
        past_kumo_bot = min(span_a.iloc[past_idx], span_b.iloc[past_idx])
        
        if pd.isna(past_kumo_top) or pd.isna(today_kumo_top):
            continue
        
        # ==============================================
        # [신호 1] 구름대 하단 터치 (구름 아래 → 구름 터치/진입)
        # ==============================================
        if past_close < past_kumo_bot:  # 과거에 구름 아래
            # 오늘 고가 또는 종가가 구름 터치/진입
            if today_high >= today_kumo_bot or today_close >= today_kumo_bot:
                penetration = (today_high - today_kumo_bot) / today_kumo_bot * 100
                sig_text = f"🔵하단터치({days_ago}일전,+{penetration:.1f}%)"
                if sig_text not in signals:
                    signals.append(sig_text)
                    signal_types.append("BOTTOM_TOUCH")
                    max_priority = max(max_priority, 80)
        
        # ==============================================
        # [신호 2] 구름대 내부 눌림목 (구름 안 → 구름 안)
        # ==============================================
        was_in_kumo = past_kumo_bot <= past_close <= past_kumo_top
        is_in_kumo = (today_kumo_bot <= today_close <= today_kumo_top) or \
                     (today_kumo_bot <= today_low <= today_kumo_top)
        
        if was_in_kumo and is_in_kumo:
            depth = (today_kumo_top - today_low) / today_kumo_top * 100
            sig_text = f"🟡내부눌림({days_ago}일전,깊이{depth:.1f}%)"
            if sig_text not in signals:
                signals.append(sig_text)
                signal_types.append("INSIDE_PULLBACK")
                max_priority = max(max_priority, 75)
        
        # ==============================================
        # [신호 5] 구름대 위 눌림목 (구름 위 → 구름 터치/진입)
        # ==============================================
        was_above_kumo = past_close > past_kumo_top or past_low > past_kumo_top
        touches_kumo = (today_close <= today_kumo_top) or (today_low <= today_kumo_top)
        
        if was_above_kumo and touches_kumo:
            pullback_depth = (today_kumo_top - today_low) / today_kumo_top * 100
            sig_text = f"🟢위눌림목({days_ago}일전,깊이{pullback_depth:.1f}%)"
            if sig_text not in signals:
                signals.append(sig_text)
                signal_types.append("TOP_PULLBACK")
                max_priority = max(max_priority, 85)
    
    # ==============================================
    # [신호 3] TK 골든크로스
    # ==============================================
    prev_tk = tenkan.iloc[today_idx - 1]
    prev_kj = kijun.iloc[today_idx - 1]
    
    if prev_tk <= prev_kj and today_tk > today_kj:
        if today_close > today_kumo_top:
            signals.append("⚔️TK골든(구름위)")
            signal_types.append("TK_GOLDEN_ABOVE")
            max_priority = max(max_priority, 90)
        else:
            signals.append("⚔️TK골든")
            signal_types.append("TK_GOLDEN")
            max_priority = max(max_priority, 70)
    
    # ==============================================
    # [신호 4] 거래량 증가 보너스
    # ==============================================
    if volume_surge and signals:
        signals.append(f"📊거래량+{vol_increase_pct:.0f}%")
        max_priority += 10  # 우선순위 보너스
    
    if not signals:
        return None
    
    # 현재 위치 판단
    if today_low > today_kumo_top:
        position = "구름위"
    elif today_high < today_kumo_bot:
        position = "구름아래"
    elif today_close > today_kumo_top:
        position = "구름위(일부겹침)"
    elif today_close < today_kumo_bot:
        position = "구름아래(일부겹침)"
    else:
        position = "구름안"
    
    tk_status = "TK골든" if today_tk > today_kj else "TK데드"
    
    # 양운 두께
    kumo_thickness = (today_kumo_top - today_kumo_bot) / today_close * 100
    
    current_status = f"양운({kumo_thickness:.1f}%) | {position} | {tk_status}"
    
    return {
        'signals': signals,
        'signal_types': list(set(signal_types)),
        'priority': max_priority,
        'current_status': current_status,
        'current_price': today_close,
        'volume_surge': volume_surge,
        'kumo_thickness': kumo_thickness
    }

# ==========================================
# 3. 차트에 매매 포인트 표시
# ==========================================
def show_chart_with_signals(ticker, signal_data):
    print(f"\n🎨 [{ticker}] 양운 눌림목 차트 생성 중...")
    df = yf.Ticker(ticker).history(period="1y")
    
    # 지표 계산
    h9 = df['High'].rolling(9).max(); l9 = df['Low'].rolling(9).min()
    tenkan = (h9 + l9) / 2
    
    h26 = df['High'].rolling(26).max(); l26 = df['Low'].rolling(26).min()
    kijun = (h26 + l26) / 2
    
    span_a = (tenkan + kijun) / 2
    h52 = df['High'].rolling(52).max(); l52 = df['Low'].rolling(52).min()
    span_b = (h52 + l52) / 2
    
    chikou = df['Close'].shift(-26)
    vol_ma5 = df['Volume'].rolling(5).mean()
    
    # 최근 120일
    plot_df = df.iloc[-120:].copy()
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.03, 
                        row_heights=[0.7, 0.3])

    # 캔들스틱
    fig.add_trace(go.Candlestick(
        x=plot_df.index, 
        open=plot_df['Open'], 
        high=plot_df['High'],
        low=plot_df['Low'], 
        close=plot_df['Close'], 
        name='Price'
    ), row=1, col=1)
    
    # 전환선/기준선
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=tenkan.iloc[-120:], 
        line=dict(color='orange', width=1.5), 
        name='전환선(9)'
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=kijun.iloc[-120:], 
        line=dict(color='cyan', width=1.5), 
        name='기준선(26)'
    ), row=1, col=1)
    
    # ==============================================
    # 구름대 (양운/음운 구별)
    # ==============================================
    span_a_plot = span_a.iloc[-120:]
    span_b_plot = span_b.iloc[-120:]
    
    # 양운: 선행A > 선행B (초록색)
    # 음운: 선행A < 선행B (빨간색)
    for i in range(len(plot_df) - 1):
        if pd.notna(span_a_plot.iloc[i]) and pd.notna(span_b_plot.iloc[i]):
            is_bullish = span_a_plot.iloc[i] > span_b_plot.iloc[i]
            
            # 구간별로 양운/음운 색상 구분
            x_segment = plot_df.index[i:i+2]
            
            if is_bullish:
                # 양운 (초록 구름)
                fig.add_trace(go.Scatter(
                    x=x_segment,
                    y=span_a_plot.iloc[i:i+2],
                    line=dict(color='lime', width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ), row=1, col=1)
                
                fig.add_trace(go.Scatter(
                    x=x_segment,
                    y=span_b_plot.iloc[i:i+2],
                    fill='tonexty',
                    fillcolor='rgba(0,255,0,0.2)',
                    line=dict(color='lime', width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ), row=1, col=1)
            else:
                # 음운 (빨간 구름)
                fig.add_trace(go.Scatter(
                    x=x_segment,
                    y=span_b_plot.iloc[i:i+2],
                    line=dict(color='red', width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ), row=1, col=1)
                
                fig.add_trace(go.Scatter(
                    x=x_segment,
                    y=span_a_plot.iloc[i:i+2],
                    fill='tonexty',
                    fillcolor='rgba(255,0,0,0.2)',
                    line=dict(color='red', width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ), row=1, col=1)
    
    # 선행스팬 선
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=span_a_plot,
        line=dict(color='green', width=1, dash='dot'),
        name='선행A'
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=span_b_plot,
        line=dict(color='darkred', width=1, dash='dot'),
        name='선행B'
    ), row=1, col=1)
    
    # 후행스팬
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=chikou.iloc[-120:], 
        line=dict(color='magenta', width=2, dash='dot'), 
        name='후행스팬'
    ), row=1, col=1)
    
    # ==============================================
    # 오늘 매수 신호 표시
    # ==============================================
    if signal_data and signal_data['signals']:
        today_date = plot_df.index[-1]
        today_price = plot_df['Low'].iloc[-1] * 0.96
        
        signal_text = '\n'.join(signal_data['signals'][:3])  # 최대 3개
        
        fig.add_annotation(
            x=today_date, y=today_price,
            text=f"⭐매수신호⭐\nP{signal_data['priority']}\n{signal_text}",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.5,
            arrowwidth=3,
            arrowcolor='yellow',
            font=dict(size=10, color='yellow'),
            bgcolor='rgba(0,0,0,0.8)',
            bordercolor='yellow',
            borderwidth=2,
            row=1, col=1
        )
    
    # 거래량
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
        y=vol_ma5.iloc[-120:],
        line=dict(color='yellow', width=1),
        name='Vol MA5'
    ), row=2, col=1)

    # 범례
    legend_text = "🟢양운(초록구름) | 🔴음운(빨간구름)"

    fig.update_layout(
        title=f'{ticker} | {signal_data["current_status"]} | 우선순위: {signal_data["priority"]}<br>{legend_text}',
        template='plotly_dark', 
        height=900, 
        xaxis_rangeslider_visible=False
    )
    
    fig.show()

# ==========================================
# 4. 메인 실행
# ==========================================
def main():
    print("\n" + "="*80)
    print(" 일목균형표 양운 눌림목 매매 시스템")
    print("="*80)
    print("\n📋 탐지 조건 (양운 필수):")
    print("  1. 🔵 구름대 하단 터치: 1~5일전 구름 아래 → 오늘 구름 터치/진입")
    print("  2. 🟡 구름대 내부 눌림목: 1~5일전 구름 안 → 오늘 구름 안")
    print("  3. ⚔️  TK 골든크로스")
    print("  4. 📊 거래량 증가: 5일 평균 대비 20% 이상 (우선순위 +10)")
    print("  5. 🟢 구름대 위 눌림목: 1~5일전 구름 위 → 오늘 구름 터치/진입")
    
    lookback = input("\n📅 눌림목 체크 기간 (기본 5일): ").strip()
    lookback_days = int(lookback) if lookback else 5
    
    print(f"\n✅ 양운 상태에서 최근 {lookback_days}일 이내 눌림목 탐지 시작\n")
    
    all_tickers = get_sp500_tickers()
    if not all_tickers: return
    
    results = []
    print(f"\n⏳ S&P 500 양운 종목 스캔 중... ({len(all_tickers)}개)\n")
    
    for ticker in tqdm(all_tickers):
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period="1y")
            if df.empty: continue
            
            res = find_buy_signals(df, lookback_days)
            
            if res:
                results.append({
                    'Ticker': ticker,
                    '우선순위': res['priority'],
                    '신호수': len(res['signals']),
                    '신호': ', '.join(res['signals'][:2]),
                    '현재상태': res['current_status'],
                    'Price': round(res['current_price'], 2),
                    '거래량': '📊+' if res['volume_surge'] else '',
                    '_data': res
                })
        except:
            continue

    if results:
        res_df = pd.DataFrame(results)
        display_df = res_df.drop(columns=['_data']).sort_values(by='우선순위', ascending=False)
        
        pd.set_option('display.max_colwidth', None)
        pd.set_option('display.width', 250)
        
        print("\n" + "="*150)
        print(f" 🎯 양운 눌림목 매수 시그널: {len(display_df)}개")
        print("="*150)
        print("\n💡 우선순위:")
        print("   100점: TK골든(구름위)+거래량 | 95점: 위눌림목+거래량 | 90점: TK골든(구름위)")
        print("   85점: 위눌림목 | 80점: 하단터치 | 75점: 내부눌림목 | 70점: TK골든")
        print("="*150 + "\n")
        print(display_df.to_string(index=False))
        
        # 상세 내역
        print("\n" + "="*150)
        print(" 📋 상위 15개 종목 상세")
        print("="*150)
        
        for _, row in res_df.head(15).iterrows():
            ticker = row['Ticker']
            data = row['_data']
            print(f"\n[{ticker}] {data['current_status']} | ${data['current_price']:.2f}")
            print(f"  신호: {', '.join(data['signals'])}")
            print(f"  타입: {', '.join(data['signal_types'])}")
        
        print("\n" + "="*150)
        
        # 차트
        while True:
            target = input("\n🔎 차트 확인 (티커 입력 또는 q): ").strip().upper()
            if target == 'Q': break
            if target:
                match = res_df[res_df['Ticker'] == target]
                if not match.empty:
                    show_chart_with_signals(target, match.iloc[0]['_data'])
                else:
                    print(f"❌ {target}는 결과에 없습니다.")
    else:
        print(f"\n❌ 양운 상태에서 눌림목 신호가 없습니다.")
        print("💡 검색 기간을 늘려보거나 시장 상황을 확인하세요.")

if __name__ == "__main__":
    main()