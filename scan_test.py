import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# 1) Ichimoku (표준: span A/B는 +26 shift)
# ============================================================
def calc_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    h9 = out['High'].rolling(9).max()
    l9 = out['Low'].rolling(9).min()
    out['tenkan'] = (h9 + l9) / 2

    h26 = out['High'].rolling(26).max()
    l26 = out['Low'].rolling(26).min()
    out['kijun'] = (h26 + l26) / 2

    out['span_a'] = ((out['tenkan'] + out['kijun']) / 2).shift(26)

    h52 = out['High'].rolling(52).max()
    l52 = out['Low'].rolling(52).min()
    out['span_b'] = ((h52 + l52) / 2).shift(26)

    out['chikou'] = out['Close'].shift(-26)
    return out


def kumo_top_bot(df: pd.DataFrame, i: int):
    sa = df['span_a'].iloc[i]
    sb = df['span_b'].iloc[i]
    if pd.isna(sa) or pd.isna(sb):
        return None, None
    return max(sa, sb), min(sa, sb)


# ============================================================
# 2) 신호 A: 하단 터치(연속 below → 오늘 첫 touch/enter), k=1~3
# ============================================================
def signal_bottom_touch_continuous(df: pd.DataFrame, idx: int, max_k: int = 3):
    signals = []
    prio = 0

    top_t, bot_t = kumo_top_bot(df, idx)
    if bot_t is None:
        return [], 0

    close_t = df['Close'].iloc[idx]
    high_t = df['High'].iloc[idx]

    # 오늘 touch/enter 트리거
    if not ((high_t >= bot_t) or (close_t >= bot_t)):
        return [], 0

    for k in range(1, max_k + 1):
        base = idx - k
        if base < 0:
            continue

        top_b, bot_b = kumo_top_bot(df, base)
        if bot_b is None:
            continue

        # 1) 기준일 below
        if not (df['Close'].iloc[base] < bot_b):
            continue

        # 2) 그 다음날~어제까지 below 유지(종가가 bot 이상이면 무효)
        ok = True
        for j in range(base + 1, idx):
            top_j, bot_j = kumo_top_bot(df, j)
            if bot_j is None:
                ok = False
                break
            if df['Close'].iloc[j] >= bot_j:
                ok = False
                break
        if not ok:
            continue

        # 3) 오늘 라벨: close가 bot 이상이면 '진입', 아니면 '터치'
        kind = "진입" if close_t >= bot_t else "터치"
        penetration = (high_t - bot_t) / bot_t * 100 if bot_t > 0 else 0
        signals.append(f"🔵하단{kind}(k={k}, +{penetration:.1f}%)")
        prio = max(prio, 80)

    return signals, prio


# ============================================================
# 3) 신호 B: (D-1 또는 D-2) 구름 '터치 vs 진입' (사용자 정의)
# ============================================================
def signal_touch_enter_d12(df: pd.DataFrame, idx: int):
    signals = []
    prio = 0

    for k in [1, 2]:
        p = idx - k
        if p < 0:
            continue

        top_p, bot_p = kumo_top_bot(df, p)
        if bot_p is None:
            continue

        low_p = df['Low'].iloc[p]
        close_p = df['Close'].iloc[p]
        high_p = df['High'].iloc[p]

        # 캔들이 구름 영역과 겹치면 접촉
        touched = (low_p <= top_p) and (high_p >= bot_p)
        if not touched:
            continue

        if close_p > top_p:
            signals.append(f"🟦터치(D-{k})")
            prio = max(prio, 60)
        elif bot_p <= close_p <= top_p:
            signals.append(f"🟧진입(D-{k})")
            prio = max(prio, 65)

    return signals, prio


# ============================================================
# 4) 신호 C: 구름 안에서 하향X, 횡보~소폭상향(0~+2%), 저점갱신X
# ============================================================
def signal_inside_sideways_up(df: pd.DataFrame, idx: int, m: int = 5, up_pct: float = 0.02):
    if idx - m < 0:
        return [], 0

    top_t, bot_t = kumo_top_bot(df, idx)
    if bot_t is None:
        return [], 0

    close_t = df['Close'].iloc[idx]
    low_t = df['Low'].iloc[idx]

    # 오늘 구름 안
    if not (bot_t <= close_t <= top_t):
        return [], 0

    close_m = df['Close'].iloc[idx - m]
    if close_m <= 0:
        return [], 0

    ret = close_t / close_m - 1
    if not (0 <= ret <= up_pct):
        return [], 0

    prev_lows = df['Low'].iloc[idx - m: idx]  # 오늘 제외
    if low_t < prev_lows.min():
        return [], 0

    return [f"🟡구름안횡보~상향({m}D,{ret*100:.1f}%)"], 75


# ============================================================
# 5) 신호 D: TK 골든크로스 추가
#    - 전일: tenkan <= kijun
#    - 금일: tenkan > kijun
#    - 금일 종가가 구름 위면 라벨/우선순위 업
# ============================================================
def signal_tk_golden(df: pd.DataFrame, idx: int):
    if idx <= 0:
        return [], 0

    prev_tk = df['tenkan'].iloc[idx - 1]
    prev_kj = df['kijun'].iloc[idx - 1]
    tk = df['tenkan'].iloc[idx]
    kj = df['kijun'].iloc[idx]

    if pd.isna(prev_tk) or pd.isna(prev_kj) or pd.isna(tk) or pd.isna(kj):
        return [], 0

    if not (prev_tk <= prev_kj and tk > kj):
        return [], 0

    top_t, bot_t = kumo_top_bot(df, idx)
    if bot_t is None:
        return ["⚔️TK골든"], 70

    close_t = df['Close'].iloc[idx]
    if close_t > top_t:
        return ["⚔️TK골든(구름위)"], 90
    else:
        return ["⚔️TK골든"], 70


# ============================================================
# 6) 하루(idx)를 "오늘"로 보고 신호 종합
# ============================================================
def find_buy_signals_at_index(df: pd.DataFrame, idx: int):
    top_t, bot_t = kumo_top_bot(df, idx)
    if bot_t is None:
        return None

    # 전제: 양운
    sa = df['span_a'].iloc[idx]
    sb = df['span_b'].iloc[idx]
    if not (sa > sb):
        return None

    signals = []
    prios = []

    s1, p1 = signal_bottom_touch_continuous(df, idx, max_k=3)
    if s1:
        signals += s1
        prios.append(p1)

    s2, p2 = signal_touch_enter_d12(df, idx)
    if s2:
        signals += s2
        prios.append(p2)

    s3, p3 = signal_inside_sideways_up(df, idx, m=5, up_pct=0.02)
    if s3:
        signals += s3
        prios.append(p3)

    # ✅ TK 골든크로스 추가
    s4, p4 = signal_tk_golden(df, idx)
    if s4:
        signals += s4
        prios.append(p4)

    if not signals:
        return None

    close_t = df['Close'].iloc[idx]
    kumo_thickness = (top_t - bot_t) / close_t * 100 if close_t else np.nan
    position = "구름안" if (bot_t <= close_t <= top_t) else ("구름위" if close_t > top_t else "구름아래")

    return {
        "signals": signals,
        "priority": int(max(prios) if prios else 0),
        "status": f"양운({kumo_thickness:.1f}%) | {position}",
        "price": float(close_t),
    }


# ============================================================
# 7) 최근 N거래일 스캔
# ============================================================
def scan_signals_last_n_days(ticker: str, n_days: int = 90):
    raw = yf.Ticker(ticker).history(period="2y", auto_adjust=False)
    if raw.empty:
        raise ValueError("데이터를 못 불러왔어요. 티커를 확인해 주세요.")

    df = calc_ichimoku(raw).dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    start_idx = max(0, len(df) - n_days)

    results = []
    for idx in range(start_idx, len(df)):
        sig = find_buy_signals_at_index(df, idx)
        if sig:
            dt = df.index[idx]
            results.append({
                "Date": dt,
                "Ticker": ticker,
                "Priority": sig["priority"],
                "Signals": " / ".join(sig["signals"]),
                "Status": sig["status"],
                "Price": round(sig["price"], 2),
            })

    res_df = pd.DataFrame(results).sort_values(["Priority", "Date"], ascending=[False, True])
    return df, res_df


# ============================================================
# 8) Plotly 차트 + 매수 위치(별 마커) 표시
# ============================================================
def plot_signals(ticker: str, df: pd.DataFrame, sig_df: pd.DataFrame, plot_days: int = 150):
    plot_df = df.iloc[-plot_days:].copy()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.72, 0.28]
    )

    fig.add_trace(go.Candlestick(
        x=plot_df.index,
        open=plot_df["Open"], high=plot_df["High"],
        low=plot_df["Low"], close=plot_df["Close"],
        name="Price"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["tenkan"], name="전환선(9)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["kijun"],  name="기준선(26)"), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["span_a"],
        name="선행A", line=dict(dash="dot")
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["span_b"],
        name="선행B", fill="tonexty", line=dict(dash="dot")
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["chikou"],
        name="후행스팬", line=dict(dash="dot")
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=plot_df.index, y=plot_df["Volume"],
        name="Volume", showlegend=False
    ), row=2, col=1)

    if sig_df is not None and not sig_df.empty:
        sig_in = sig_df[sig_df["Date"].between(plot_df.index.min(), plot_df.index.max())].copy()
        if not sig_in.empty:
            y_map = plot_df["Low"].to_dict()
            xs, ys, hovers = [], [], []

            for _, r in sig_in.iterrows():
                d = r["Date"]
                if d in y_map:
                    xs.append(d)
                    ys.append(y_map[d] * 0.98)
                    hovers.append(
                        f"<b>{d.date()}</b>"
                        f"<br>Priority: {r['Priority']}"
                        f"<br>{r['Signals']}"
                        f"<br>{r['Status']}"
                        f"<br>Close: {r['Price']}"
                    )

            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                mode="markers",
                marker=dict(size=11, symbol="star"),
                name="BUY signals",
                hovertext=hovers,
                hoverinfo="text"
            ), row=1, col=1)

    fig.update_layout(
        title=f"{ticker} | 매수 신호 표시(최근 {plot_days}일)",
        template="plotly_dark",
        height=900,
        xaxis_rangeslider_visible=False
    )
    fig.show()


# ============================================================
# 9) 실행
# ============================================================
def main():
    print("=" * 80)
    print("일목균형표 - 단일 종목 90일 신호 스캔 + 차트 표시")
    print("=" * 80)

    ticker = input("티커 입력 (예: AAPL): ").strip().upper()
    if not ticker:
        print("티커를 입력해 주세요.")
        return

    n = input("확인할 기간 (기본 90거래일): ").strip()
    n_days = int(n) if n else 90

    df, sig_df = scan_signals_last_n_days(ticker, n_days=n_days)

    if sig_df.empty:
        print(f"\n❌ 최근 {n_days}거래일 동안 조건을 만족한 매수 신호가 없습니다.")
        return

    pd.set_option("display.max_colwidth", None)
    print(f"\n✅ 최근 {n_days}거래일 매수 신호: {len(sig_df)}건\n")
    print(sig_df.to_string(index=False))

    ans = input("\n차트로 신호 표시할까요? (y/n): ").strip().lower()
    if ans == "y":
        plot_signals(ticker, df, sig_df, plot_days=max(150, n_days + 60))


if __name__ == "__main__":
    main()