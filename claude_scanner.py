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
# 2. 실전 매매 포인트 탐지
# ==========================================
def find_buy_signals(df, lookback_days=30):
    """
    실전 매매 신호 탐지
    1. 구름대 돌파 (3일 이내)
    2. 눌림목 (구름대 위 → 구름대 내부)
    3. 눌림목 + 거래량 증가
    4. TK 골든크로스
    5. 후행스팬 돌파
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
    
    vol_ma20 = df['Volume'].rolling(20).mean()
    
    buy_points = []  # 매수 포인트 저장
    
    for i in range(lookback_days):
        idx = -1 - i
        prev_idx = idx - 1
        
        if idx < -len(df) + 1: continue
        
        day_label = "오늘" if i == 0 else f"{i}일전"
        signals = []
        signal_type = None
        priority = 0  # 우선순위 (높을수록 강력)
        
        # 기본 데이터
        close = df['Close'].iloc[idx]
        prev_close = df['Close'].iloc[prev_idx]
        volume = df['Volume'].iloc[idx]
        vol_avg = vol_ma20.iloc[idx]
        
        kumo_top = max(span_a.iloc[idx], span_b.iloc[idx])
        kumo_bot = min(span_a.iloc[idx], span_b.iloc[idx])
        prev_kumo_top = max(span_a.iloc[prev_idx], span_b.iloc[prev_idx])
        prev_kumo_bot = min(span_a.iloc[prev_idx], span_b.iloc[prev_idx])
        
        tk = tenkan.iloc[idx]
        kj = kijun.iloc[idx]
        prev_tk = tenkan.iloc[prev_idx]
        prev_kj = kijun.iloc[prev_idx]
        
        # ==============================================
        # [신호 1] 구름대 돌파 (최근 3일 이내)
        # ==============================================
        if i <= 3:  # 3일 이내만 체크
            if prev_close < prev_kumo_top and close > kumo_top:
                thickness = (kumo_top - kumo_bot) / close * 100
                signals.append(f"☁️구름돌파(두께{thickness:.1f}%)")
                signal_type = "BREAKOUT"
                priority = 80
        
        # ==============================================
        # [신호 2] 눌림목 (구름 위 → 구름 안)
        # ==============================================
        # 이전에 구름 위에 있었고, 현재 구름 안으로 들어옴
        is_in_kumo = kumo_bot <= close <= kumo_top
        was_above_kumo = prev_close > prev_kumo_top
        
        if was_above_kumo and is_in_kumo:
            signals.append("📉눌림목진입(구름안)")
            signal_type = "PULLBACK"
            priority = 70
            
            # [신호 3] 눌림목 + 거래량 증가 (가장 강력!)
            if volume > vol_avg * 1.2:
                vol_increase = (volume / vol_avg - 1) * 100
                signals.append(f"📊+거래량(+{vol_increase:.0f}%)")
                signal_type = "PULLBACK_VOLUME"
                priority = 90  # 최우선!
        
        # 눌림목 이후 반등 (구름 안 → 구름 위)
        was_in_kumo = prev_kumo_bot <= prev_close <= prev_kumo_top
        is_above_kumo = close > kumo_top
        
        if was_in_kumo and is_above_kumo:
            signals.append("🚀눌림목반등(구름위)")
            signal_type = "PULLBACK_BOUNCE"
            priority = 85
        
        # ==============================================
        # [신호 4] TK 골든크로스
        # ==============================================
        if prev_tk <= prev_kj and tk > kj:
            # 크로스 시점의 위치 확인
            if close > kumo_top:
                signals.append("⚔️TK크로스(구름위)")
                priority = max(priority, 75)
            else:
                signals.append("⚔️TK크로스")
                priority = max(priority, 60)
            
            if signal_type is None:
                signal_type = "TK_GOLDEN"
        
        # ==============================================
        # [신호 5] 후행스팬 돌파
        # ==============================================
        if idx - 26 >= -len(df):
            target_high = df['High'].iloc[idx - 26]
            prev_target = df['High'].iloc[prev_idx - 26]
            
            if prev_close <= prev_target and close > target_high:
                signals.append("🔙후행스팬돌파")
                priority = max(priority, 70)
                
                if signal_type is None:
                    signal_type = "CHIKOU"
        
        # 신호가 있으면 저장
        if signals and signal_type:
            buy_points.append({
                'day': day_label,
                'days_ago': i,
                'type': signal_type,
                'priority': priority,
                'signals': signals,
                'price': close,
                'volume_surge': volume > vol_avg * 1.2
            })
    
    # 현재 상태 분석
    curr_close = df['Close'].iloc[-1]
    curr_kumo_top = max(span_a.iloc[-1], span_b.iloc[-1])
    curr_kumo_bot = min(span_a.iloc[-1], span_b.iloc[-1])
    curr_tk = tenkan.iloc[-1]
    curr_kj = kijun.iloc[-1]
    
    # 현재 위치 판단
    if curr_close > curr_kumo_top:
        position = "구름위"
    elif curr_close < curr_kumo_bot:
        position = "구름아래"
    else:
        position = "구름안(눌림목?)"
    
    tk_status = "TK골든" if curr_tk > curr_kj else "TK데드"
    kumo_type = "양운" if span_a.iloc[-1] > span_b.iloc[-1] else "음운"
    
    current_status = f"{position} | {tk_status} | {kumo_type}"
    
    if not buy_points:
        return None
    
    # 우선순위 정렬
    buy_points.sort(key=lambda x: (-x['priority'], x['days_ago']))
    
    return {
        'total_signals': len(buy_points),
        'buy_points': buy_points,
        'current_status': current_status,
        'current_price': curr_close,
        'best_signal': buy_points[0]  # 최우선 신호
    }

# ==========================================
# 3. 차트에 매매 포인트 표시
# ==========================================
def show_chart_with_signals(ticker, signal_data):
    print(f"\n🎨 [{ticker}] 매매 포인트 차트 생성 중...")
    df = yf.Ticker(ticker).history(period="1y")
    
    # 지표 계산
    h9 = df['High'].rolling(9).max(); l9 = df['Low'].rolling(9).min()
    tenkan = (h9 + l9) / 2
    
    h26 = df['High'].rolling(26).max(); l26 = df['Low'].rolling(26).min()
    kijun = (h26 + l26) / 2
    
    # 선행스팬: 현재 계산 후 미래 26일로 이동
    span_a_base = (tenkan + kijun) / 2
    h52 = df['High'].rolling(52).max(); l52 = df['Low'].rolling(52).min()
    span_b_base = (h52 + l52) / 2
    
    # 미래 26일 확장을 위한 날짜 생성
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date, periods=27, freq='D')[1:]  # 내일부터 26일
    
    # 선행스팬을 미래로 확장
    span_a_extended = pd.concat([
        span_a_base,
        pd.Series([span_a_base.iloc[-1]] * 26, index=future_dates)
    ])
    
    span_b_extended = pd.concat([
        span_b_base,
        pd.Series([span_b_base.iloc[-1]] * 26, index=future_dates)
    ])
    
    # 후행스팬 (26일 전으로 이동)
    chikou = df['Close'].shift(-26)
    vol_ma20 = df['Volume'].rolling(20).mean()
    
    # 최근 120일 + 미래 26일
    plot_df = df.iloc[-120:].copy()
    
    # 미래 날짜를 포함한 전체 인덱스
    extended_index = plot_df.index.union(future_dates)
    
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
    
    # 구름대
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=span_a.iloc[-120:],
        line=dict(color='green', width=1),
        name='선행A', fill=None
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=span_b.iloc[-120:],
        fill='tonexty', fillcolor='rgba(100,255,100,0.2)',
        line=dict(color='red', width=1),
        name='선행B'
    ), row=1, col=1)
    
    # 후행스팬
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=chikou.iloc[-120:], 
        line=dict(color='magenta', width=2, dash='dot'), 
        name='후행스팬'
    ), row=1, col=1)
    
    # ==============================================
    # 매매 포인트 마킹 (신호 타입별 색상)
    # ==============================================
    signal_colors = {
        'BREAKOUT': '🟢',           # 구름돌파
        'PULLBACK': '🟡',           # 눌림목
        'PULLBACK_VOLUME': '🔴',    # 눌림목+거래량 (최강!)
        'PULLBACK_BOUNCE': '🟣',    # 눌림목 반등
        'TK_GOLDEN': '🔵',          # TK크로스
        'CHIKOU': '🟤'              # 후행스팬
    }
    
    arrow_colors = {
        'BREAKOUT': 'lime',
        'PULLBACK': 'yellow',
        'PULLBACK_VOLUME': 'red',
        'PULLBACK_BOUNCE': 'purple',
        'TK_GOLDEN': 'cyan',
        'CHIKOU': 'orange'
    }
    
    if signal_data and 'buy_points' in signal_data:
        for point in signal_data['buy_points']:
            days_ago = point['days_ago']
            if days_ago < 120:
                sig_idx = -1 - days_ago
                plot_idx = len(plot_df) + sig_idx
                
                if 0 <= plot_idx < len(plot_df):
                    sig_date = plot_df.index[plot_idx]
                    sig_price = plot_df['Low'].iloc[plot_idx] * 0.97  # 아래쪽에 표시
                    
                    emoji = signal_colors.get(point['type'], '⭐')
                    color = arrow_colors.get(point['type'], 'white')
                    
                    # 우선순위 표시
                    priority_text = f"P{point['priority']}"
                    
                    fig.add_annotation(
                        x=sig_date, y=sig_price,
                        text=f"{emoji} {priority_text}",
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1.5,
                        arrowwidth=2,
                        arrowcolor=color,
                        font=dict(size=11, color=color),
                        bgcolor='rgba(0,0,0,0.7)',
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
        y=vol_ma20.iloc[-120:],
        line=dict(color='yellow', width=1),
        name='Vol MA20'
    ), row=2, col=1)

    # 범례 추가
    legend_text = (
        "매매 포인트: "
        "🔴최강(눌림목+거래량) | 🟣반등 | 🟢돌파 | 🟡눌림목 | 🔵TK | 🟤후행"
    )

    fig.update_layout(
        title=f'{ticker} | 신호: {signal_data["total_signals"]}개 | {signal_data["current_status"]}<br>{legend_text}',
        template='plotly_dark', 
        height=900, 
        xaxis_rangeslider_visible=False
    )
    
    fig.show()

# ==========================================
# 4. 메인 실행
# ==========================================
def main():
    print("\n" + "="*70)
    print(" 일목균형표 실전 매매 포인트 스캐너")
    print("="*70)
    print("\n📋 탐지 신호:")
    print("  1. 구름대 돌파 (3일 이내)")
    print("  2. 눌림목 (구름위 → 구름안)")
    print("  3. 눌림목 + 거래량 증가 ⭐최강")
    print("  4. TK 골든크로스")
    print("  5. 후행스팬 돌파")
    
    lookback = input("\n📅 검색 기간 (기본 30일): ").strip()
    lookback_days = int(lookback) if lookback else 30
    
    print(f"\n✅ 최근 {lookback_days}일 이내 매매 포인트 탐지 시작\n")
    
    all_tickers = get_sp500_tickers()
    if not all_tickers: return
    
    results = []
    print(f"\n⏳ S&P 500 전수 조사 중... ({len(all_tickers)}개)\n")
    
    for ticker in tqdm(all_tickers):
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period="1y")
            if df.empty: continue
            
            res = find_buy_signals(df, lookback_days)
            
            if res:
                best = res['best_signal']
                
                # 신호 타입 한글 변환
                type_kr = {
                    'BREAKOUT': '구름돌파',
                    'PULLBACK': '눌림목',
                    'PULLBACK_VOLUME': '눌림목+거래량⭐',
                    'PULLBACK_BOUNCE': '눌림목반등',
                    'TK_GOLDEN': 'TK크로스',
                    'CHIKOU': '후행스팬'
                }
                
                results.append({
                    'Ticker': ticker,
                    '우선순위': best['priority'],
                    '신호수': res['total_signals'],
                    '최강신호': f"{best['day']}({type_kr.get(best['type'], best['type'])})",
                    '현재상태': res['current_status'],
                    'Price': round(res['current_price'], 2),
                    '_data': res
                })
        except:
            continue

    if results:
        res_df = pd.DataFrame(results)
        display_df = res_df.drop(columns=['_data']).sort_values(by='우선순위', ascending=False)
        
        pd.set_option('display.max_colwidth', None)
        pd.set_option('display.width', 200)
        
        print("\n" + "="*130)
        print(f" 🎯 매매 포인트 탐지 완료: {len(display_df)}개")
        print("="*130)
        print("\n💡 우선순위:")
        print("   90점: 🔥 눌림목+거래량 (최강!) | 85점: 눌림목반등 | 80점: 구름돌파")
        print("   75점: TK크로스(구름위) | 70점: 눌림목/후행스팬 | 60점: TK크로스")
        print("="*130 + "\n")
        print(display_df.to_string(index=False))
        
        # 상세 내역
        print("\n" + "="*130)
        print(" 📋 상위 20개 종목 상세 신호")
        print("="*130)
        
        for _, row in res_df.head(20).iterrows():
            ticker = row['Ticker']
            data = row['_data']
            print(f"\n[{ticker}] {data['current_status']} | 현재가: ${data['current_price']:.2f}")
            
            for point in data['buy_points'][:5]:  # 최근 5개
                sig_str = ', '.join(point['signals'])
                print(f"  • {point['day']:8s} [P{point['priority']}] {point['type']:20s} - {sig_str}")
        
        print("\n" + "="*130)
        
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
        print(f"\n❌ 최근 {lookback_days}일 내 매매 신호가 없습니다.")
        print("💡 검색 기간을 늘려보세요.")

if __name__ == "__main__":
    main()