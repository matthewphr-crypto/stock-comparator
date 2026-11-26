"""Intraday Stock Comparator - Streamlit app.

Compares up to 8 tickers on momentum, volume, support/resistance and
fundamentals, and ranks them with a configurable "bounce score".
Educational tool only - not financial advice.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

MAX_TICKERS = 8

st.set_page_config(page_title="Intraday Stock Comparator", page_icon="📈", layout="wide")


# ----------------------------------------------------------------------------
# Data loading (cached so reruns and widget tweaks don't re-hit Yahoo)
# ----------------------------------------------------------------------------
@st.cache_data(ttl=60, show_spinner=False)
def load_prices(ticker: str):
    """Daily (6mo), 5-minute (5d) and 1-minute (1d) bars for one ticker."""
    t = yf.Ticker(ticker)
    daily = t.history(period="6mo", interval="1d")
    m5 = t.history(period="5d", interval="5m")
    m1 = t.history(period="1d", interval="1m")
    return daily, m5, m1


@st.cache_data(ttl=900, show_spinner=False)
def load_fundamentals(ticker: str) -> dict:
    """Best-effort fundamentals. Fields are None when the source has no data."""
    out = {
        "Headlines": None,
        "Earnings Date": None,
        "Short Interest %": None,
        "Put/Call (nearest exp.)": None,
        "Sector": None,
    }
    try:
        t = yf.Ticker(ticker)
        try:
            info = t.info or {}
        except Exception:
            info = {}

        out["Sector"] = info.get("sector")
        short_pct = info.get("shortPercentOfFloat")
        if short_pct is not None:
            out["Short Interest %"] = round(short_pct * 100, 1)

        # News: yfinance has changed its schema, so handle both shapes.
        try:
            titles = []
            for n in (t.news or [])[:3]:
                title = n.get("title") or (n.get("content") or {}).get("title")
                if title:
                    titles.append(title[:70])
            if titles:
                out["Headlines"] = " | ".join(titles)
        except Exception:
            pass

        # Next earnings date: calendar first, then info timestamp.
        try:
            cal = t.calendar
            dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if dates:
                out["Earnings Date"] = str(dates[0])[:10]
        except Exception:
            pass
        if out["Earnings Date"] is None:
            ts = info.get("earningsTimestamp")
            if isinstance(ts, (int, float)):
                out["Earnings Date"] = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")

        # Put/call by volume for the nearest expiry only.
        try:
            exp = t.options
            if exp:
                chain = t.option_chain(exp[0])
                calls = chain.calls["volume"].fillna(0).sum()
                puts = chain.puts["volume"].fillna(0).sum()
                if calls > 0:
                    out["Put/Call (nearest exp.)"] = round(puts / calls, 2)
        except Exception:
            pass
    except Exception:
        pass
    return out


# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
def rsi_wilder(close: pd.Series, period: int = 14) -> float:
    """Standard RSI using Wilder's smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    last_gain, last_loss = avg_gain.iloc[-1], avg_loss.iloc[-1]
    if pd.isna(last_gain) or pd.isna(last_loss):
        return np.nan
    if last_loss == 0:
        return 100.0
    return 100 - 100 / (1 + last_gain / last_loss)


def compute_metrics(ticker: str, daily: pd.DataFrame, m5: pd.DataFrame, m1: pd.DataFrame):
    """Raw metrics for one ticker. Returns None if there isn't enough data."""
    if daily is None or daily.empty or len(daily) < 21:
        return None

    close = daily["Close"]
    prev_close = close.iloc[-2]

    # Use the latest 1-minute close as the live price when available.
    price = m1["Close"].iloc[-1] if m1 is not None and not m1.empty else close.iloc[-1]
    day_pct = (price - prev_close) / prev_close * 100

    # Daily-volume ratio. Note: today's bar is partial during market hours.
    avg_vol_20 = daily["Volume"].iloc[-21:-1].mean()
    rel_vol = daily["Volume"].iloc[-1] / avg_vol_20 if avg_vol_20 > 0 else 0.0

    five_d_pct = (price - close.iloc[-6]) / close.iloc[-6] * 100 if len(close) > 5 else 0.0
    high_20 = daily["High"].tail(20).max()
    off_high_pct = (high_20 - price) / high_20 * 100

    # 1-minute volume: use the last *completed* bar vs the session average,
    # because the newest bar is still filling in.
    vol_1m, rel_1m, vwap_intraday = None, None, None
    if m1 is not None and len(m1) > 2:
        done = m1["Volume"].iloc[:-1]
        vol_1m = int(done.iloc[-1])
        rel_1m = round(done.iloc[-1] / done.mean(), 2) if done.mean() > 0 else 0.0
        typical = (m1["High"] + m1["Low"] + m1["Close"]) / 3
        if m1["Volume"].sum() > 0:
            vwap_intraday = float((typical * m1["Volume"]).sum() / m1["Volume"].sum())

    support_5m = resistance_5m = None
    if m5 is not None and len(m5) >= 20:
        recent = m5.tail(80)
        support_5m = float(recent["Low"].min())
        resistance_5m = float(recent["High"].max())

    # Classic floor pivots from the previous session.
    ph, pl, pc = daily["High"].iloc[-2], daily["Low"].iloc[-2], close.iloc[-2]
    pivot = (ph + pl + pc) / 3
    r1, s1 = 2 * pivot - pl, 2 * pivot - ph

    last15 = daily.tail(15)
    high_vol_level = last15.loc[last15["Volume"].idxmax(), "Close"]
    last10 = daily.tail(10)
    vwap_10d = (last10["Close"] * last10["Volume"]).sum() / last10["Volume"].sum()

    sma20 = close.rolling(20).mean().iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else np.nan

    return {
        "Ticker": ticker,
        "Price": price,
        "Day %": day_pct,
        "Rel Volume": rel_vol,
        "1Min Vol": vol_1m,
        "Rel 1Min Vol": rel_1m,
        "5D %": five_d_pct,
        "RSI": rsi_wilder(close),
        "Off 20D High %": off_high_pct,
        "Support (5m)": support_5m,
        "Resistance (5m)": resistance_5m,
        "S1": s1,
        "Pivot": pivot,
        "R1": r1,
        "High Vol Level": high_vol_level,
        "VWAP (today)": vwap_intraday,
        "VWAP (10D)": vwap_10d,
        "SMA 20": sma20,
        "SMA 50": sma50,
    }


def bounce_score(df: pd.DataFrame, w: dict) -> pd.Series:
    """Heuristic: reward heavy volume on a pullback that's off its highs."""
    return (
        df["Rel Volume"] * w["vol"]
        + df["Day %"].clip(upper=0).abs() * w["drop"]
        + df["Off 20D High %"].clip(lower=0) * w["high"]
        + (-df["5D %"]).clip(lower=0) * w["fiveday"]
    )


def fetch_one(ticker: str):
    """Fetch + compute for one ticker. Returns (metrics|None, fundamentals, daily, error)."""
    try:
        daily, m5, m1 = load_prices(ticker)
        metrics = compute_metrics(ticker, daily, m5, m1)
        if metrics is None:
            return None, {}, None, "Not enough price history (need 20+ daily bars)."
        return metrics, load_fundamentals(ticker), daily, None
    except Exception as e:  # network / bad ticker
        return None, {}, None, str(e)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.title("📈 Intraday Stock Comparator")
st.caption("Momentum, volume, key levels and fundamentals side by side. Educational use only, not financial advice.")

with st.sidebar:
    st.header("Settings")
    tickers_input = st.text_input("Tickers (comma separated)", value="NVDA, AMD, INTC")
    raw = [t.strip().upper() for t in tickers_input.replace(";", ",").split(",") if t.strip()]
    tickers = list(dict.fromkeys(raw))  # de-duplicate, keep order
    if len(tickers) > MAX_TICKERS:
        st.warning(f"Showing the first {MAX_TICKERS} tickers.")
        tickers = tickers[:MAX_TICKERS]

    with st.expander("Bounce score weights"):
        weights = {
            "vol": st.slider("Relative volume", 0, 60, 30),
            "drop": st.slider("Today's drop", 0, 20, 5),
            "high": st.slider("Distance below 20D high", 0.0, 5.0, 1.2, 0.1),
            "fiveday": st.slider("5-day decline", 0.0, 5.0, 1.5, 0.1),
        }
        st.caption("A simple heuristic, not a prediction. Higher means heavier volume on a bigger pullback.")

    analyze = st.button("🔍 Analyze", type="primary", width="stretch")
    if st.button("🔄 Force refresh", width="stretch"):
        st.cache_data.clear()
        analyze = True

if not tickers:
    st.warning("Enter at least one ticker.")
    st.stop()

# ----------------------------------------------------------------------------
# Fetch (in parallel) and keep in session_state so results survive reruns
# ----------------------------------------------------------------------------
if analyze:
    with st.spinner(f"Fetching {len(tickers)} ticker(s)..."):
        with ThreadPoolExecutor(max_workers=min(len(tickers), 6)) as pool:
            fetched = list(pool.map(fetch_one, tickers))

    rows, funds, dailies, errors = [], {}, {}, {}
    for tkr, (m, f, d, err) in zip(tickers, fetched):
        if m is None:
            errors[tkr] = err
        else:
            rows.append(m)
            funds[tkr] = f
            dailies[tkr] = d
    st.session_state["analysis"] = {
        "rows": rows, "funds": funds, "dailies": dailies,
        "errors": errors, "time": datetime.now(),
    }

state = st.session_state.get("analysis")
if not state:
    st.info("Enter tickers on the left and click **Analyze**.")
    st.stop()

for tkr, err in state["errors"].items():
    st.warning(f"**{tkr}**: {err}")
if not state["rows"]:
    st.error("No data retrieved. Check the tickers and try again.")
    st.stop()

df = pd.DataFrame(state["rows"])
df["Bounce Score"] = bounce_score(df, weights)
df = df.sort_values("Bounce Score", ascending=False).reset_index(drop=True)
df.insert(0, "Rank", df.index + 1)

top = df.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Top candidate", top["Ticker"], f"score {top['Bounce Score']:.1f}", delta_color="off")
c2.metric("Price", f"${top['Price']:.2f}", f"{top['Day %']:+.2f}%")
c3.metric("RSI (14)", f"{top['RSI']:.0f}" if pd.notna(top["RSI"]) else "n/a")
c4.metric("Rel. volume", f"{top['Rel Volume']:.2f}x")


def style_main(d: pd.DataFrame):
    def pct_color(v):
        if pd.isna(v):
            return ""
        return "color: #16a34a" if v > 0 else "color: #dc2626" if v < 0 else ""

    def rsi_color(v):
        if pd.isna(v):
            return ""
        if v <= 30:
            return "background-color: rgba(22,163,74,.25)"   # oversold
        if v >= 70:
            return "background-color: rgba(220,38,38,.25)"   # overbought
        return ""

    return (
        d.style.map(pct_color, subset=["Day %", "5D %"])
        .map(rsi_color, subset=["RSI"])
        .format({
            "Price": "{:.2f}", "Day %": "{:+.2f}", "5D %": "{:+.2f}", "Rel Volume": "{:.2f}",
            "Rel 1Min Vol": "{:.2f}", "RSI": "{:.1f}", "Bounce Score": "{:.1f}", "1Min Vol": "{:,.0f}",
        }, na_rep="N/A")
    )


tab_compare, tab_levels, tab_news, tab_charts = st.tabs(
    ["📊 Comparison", "📍 Levels", "📰 News & fundamentals", "📈 Charts"]
)

with tab_compare:
    st.dataframe(
        style_main(df[["Rank", "Ticker", "Price", "Day %", "Rel Volume", "1Min Vol",
                       "Rel 1Min Vol", "5D %", "RSI", "Bounce Score"]]),
        width="stretch", hide_index=True,
    )
    st.caption("RSI shading: green ≤ 30 (oversold), red ≥ 70 (overbought). "
               "Today's volume is partial while the market is open, so Rel Volume reads low early in the day.")

with tab_levels:
    lv = df[["Ticker", "Price", "Support (5m)", "Resistance (5m)", "S1", "Pivot", "R1",
             "SMA 20", "SMA 50", "VWAP (today)", "VWAP (10D)", "High Vol Level"]]
    st.dataframe(lv.style.format({c: "{:.2f}" for c in lv.columns if c != "Ticker"}, na_rep="N/A"),
                 width="stretch", hide_index=True)

with tab_news:
    f_rows = []
    for tkr in df["Ticker"]:
        f = state["funds"].get(tkr, {})
        f_rows.append({
            "Ticker": tkr,
            "Sector": f.get("Sector"),
            "Earnings Date": f.get("Earnings Date"),
            "Short Interest %": f.get("Short Interest %"),
            "Put/Call (nearest exp.)": f.get("Put/Call (nearest exp.)"),
            "Headlines": f.get("Headlines"),
            "Yahoo": f"https://finance.yahoo.com/quote/{tkr}/news",
            "Google": f"https://www.google.com/search?q={tkr}+stock+news&tbm=nws",
        })
    st.dataframe(
        pd.DataFrame(f_rows).fillna("N/A"),
        column_config={
            "Yahoo": st.column_config.LinkColumn("Yahoo", display_text="Open"),
            "Google": st.column_config.LinkColumn("Google", display_text="Open"),
            "Headlines": st.column_config.TextColumn("Headlines", width="large"),
        },
        width="stretch", hide_index=True,
    )
    st.caption("Shown as N/A when Yahoo has no current data for that field.")

with tab_charts:
    pick = st.selectbox("Ticker", df["Ticker"].tolist())
    d = state["dailies"][pick].tail(90)
    row = df[df["Ticker"] == pick].iloc[0]

    fig = go.Figure(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"],
                                   close=d["Close"], name=pick))
    full = state["dailies"][pick]["Close"]
    fig.add_trace(go.Scatter(x=d.index, y=full.rolling(20).mean().loc[d.index], name="SMA 20", line=dict(width=1.5)))
    if len(full) >= 50:
        fig.add_trace(go.Scatter(x=d.index, y=full.rolling(50).mean().loc[d.index], name="SMA 50", line=dict(width=1.5)))
    for label, val in [("S1", row["S1"]), ("Pivot", row["Pivot"]), ("R1", row["R1"])]:
        fig.add_hline(y=val, line_dash="dot", opacity=0.6, annotation_text=label, annotation_position="right")
    fig.update_layout(height=480, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=30, b=0),
                      title=f"{pick} - daily with SMAs and pivot levels")
    st.plotly_chart(fig, width="stretch")

    if len(df) > 1:
        rebased = pd.DataFrame({t: state["dailies"][t]["Close"] for t in df["Ticker"]}).dropna()
        rebased = rebased.tail(60)
        rebased = rebased / rebased.iloc[0] * 100
        cmp_fig = go.Figure([go.Scatter(x=rebased.index, y=rebased[c], name=c) for c in rebased.columns])
        cmp_fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0),
                              title="Relative performance, last 60 sessions (start = 100)")
        st.plotly_chart(cmp_fig, width="stretch")

st.download_button("⬇️ Download results (CSV)", df.to_csv(index=False).encode(),
                   file_name=f"comparison_{state['time']:%Y%m%d_%H%M}.csv", mime="text/csv")
st.caption(f"Data as of {state['time']:%Y-%m-%d %H:%M}. Prices from Yahoo Finance may be delayed.")
