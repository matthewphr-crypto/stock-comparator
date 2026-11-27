"""Intraday Stock Comparator - Streamlit app (v3).

Compares up to 8 tickers on momentum, same-time-of-day volume, pre-market
activity, support/resistance and fundamentals, and ranks them with a
configurable "bounce score". Includes a backtest of that score, watchlists,
alerts and optional auto-refresh.

Educational tool only - not financial advice.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

MAX_TICKERS = 8
ET = ZoneInfo("America/New_York")
PRE_START, REG_START, REG_END, POST_END = 4 * 60, 9 * 60 + 30, 16 * 60, 20 * 60  # minutes of day, ET
TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,11}$")

APP_VERSION = "v3 - Nov 27, quote fallback"

st.set_page_config(page_title="Intraday Stock Comparator", page_icon="📈", layout="wide")


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def parse_tickers(text: str) -> list:
    raw = re.split(r"[,;\s]+", str(text).upper())
    return list(dict.fromkeys(t for t in raw if TICKER_RE.match(t)))


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


def to_et(df):
    """Clean a price frame and put its index in US/Eastern time."""
    if df is None or df.empty:
        return df
    df = df.dropna(subset=["Close"]).copy()
    if df.empty:
        return df
    idx = df.index
    df.index = idx.tz_localize(ET) if idx.tz is None else idx.tz_convert(ET)
    return df


def minutes_of_day(idx) -> np.ndarray:
    return (idx.hour * 60 + idx.minute).to_numpy()


def complete_bars(df, bar_minutes: int, now):
    """Drop the newest bar if it is still forming."""
    if df is None or df.empty:
        return df
    return df[df.index + pd.Timedelta(minutes=bar_minutes) <= now]


def market_session(now=None) -> str:
    """Clock-based US session label (does not know about holidays)."""
    now = now or datetime.now(ET)
    if now.weekday() >= 5:
        return "Closed (weekend)"
    m = now.hour * 60 + now.minute
    if PRE_START <= m < REG_START:
        return "Pre-market"
    if REG_START <= m < REG_END:
        return "Open"
    if REG_END <= m < POST_END:
        return "After-hours"
    return "Closed"


def fmt_age(minutes: float) -> str:
    if minutes < 1:
        return "just now"
    if minutes < 90:
        return f"{minutes:.0f} min ago"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h ago"
    return f"{minutes / 1440:.0f} days ago"


# ----------------------------------------------------------------------------
# Data loading (cached so reruns and widget tweaks don't re-hit Yahoo)
# ----------------------------------------------------------------------------
@st.cache_data(ttl=60, show_spinner=False)
def load_prices(ticker: str):
    """Daily (6mo), 5-minute incl. extended hours (1mo) and 1-minute (2d) bars."""
    t = yf.Ticker(ticker)
    daily = t.history(period="6mo", interval="1d")
    m5 = t.history(period="1mo", interval="5m", prepost=True)
    m1 = t.history(period="2d", interval="1m", prepost=True)

    # Yahoo's "last N days" ranges can miss today's pre-market. If the newest bar is
    # older than today on a weekday, ask again with explicit dates.
    now = datetime.now(ET)
    if now.weekday() < 5 and now.hour >= 4:
        def newest(df):
            d = to_et(df)
            return None if d is None or d.empty else d.index[-1].date()
        end = now.date() + timedelta(days=1)
        try:
            if (newest(m1) or datetime.min.date()) < now.date():
                m1b = t.history(start=now.date() - timedelta(days=3), end=end, interval="1m", prepost=True)
                if m1b is not None and not m1b.empty:
                    m1 = m1b
            if (newest(m5) or datetime.min.date()) < now.date():
                m5b = t.history(start=now.date() - timedelta(days=30), end=end, interval="5m", prepost=True)
                if m5b is not None and not m5b.empty:
                    m5 = m5b
        except Exception:
            pass
    return daily, m5, m1


@st.cache_data(ttl=60, show_spinner=False)
def load_quote(ticker: str) -> dict:
    """Yahoo's own quote fields: market state and pre-market price. A second
    source for when the minute bars lag."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        return {}
    keys = ["marketState", "preMarketPrice", "preMarketTime", "regularMarketPreviousClose"]
    return {k: info.get(k) for k in keys}


@st.cache_data(ttl=3600, show_spinner=False)
def load_long_daily(ticker: str):
    """Two years of daily bars, used only by the backtest."""
    return yf.Ticker(ticker).history(period="2y", interval="1d")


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

        try:  # yfinance has changed its news schema, so handle both shapes
            titles = []
            for n in (t.news or [])[:3]:
                title = n.get("title") or (n.get("content") or {}).get("title")
                if title:
                    titles.append(title[:70])
            if titles:
                out["Headlines"] = " | ".join(titles)
        except Exception:
            pass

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


def same_time_rel_volume(bars, latest, lookback: int = 20, min_days: int = 5) -> float:
    """Volume so far on the latest date vs. the average volume at the same
    time of day over previous days. Fair at any hour, unlike full-day averages."""
    if bars is None or bars.empty:
        return np.nan
    dates = np.array(bars.index.date)
    today = bars[dates == latest]
    if today.empty:
        return np.nan
    cutoff = int(today.index[-1].hour * 60 + today.index[-1].minute)
    prior = bars[dates < latest]
    if prior.empty:
        return np.nan
    prior = prior[minutes_of_day(prior.index) <= cutoff]
    per_day = prior.groupby(prior.index.date)["Volume"].sum().tail(lookback)
    if len(per_day) < min_days:
        return np.nan
    avg = per_day.mean()
    return float(today["Volume"].sum() / avg) if avg > 0 else np.nan


def compute_metrics(ticker: str, daily, m5, m1, now=None, quote=None):
    """Raw metrics for one ticker. Returns None if there isn't enough data."""
    now = now or datetime.now(ET)
    daily, m5, m1 = to_et(daily), to_et(m5), to_et(m1)
    if daily is None or daily.empty or len(daily) < 21:
        return None

    has_m1 = m1 is not None and not m1.empty
    has_m5 = m5 is not None and not m5.empty

    # The most recent trading date we have any data for (may be a pre-market morning).
    if has_m1:
        latest = m1.index[-1].date()
    elif has_m5:
        latest = m5.index[-1].date()
    else:
        latest = daily.index[-1].date()

    # If Yahoo's quote has a pre-market price from a later date than any bar we have,
    # treat that date as "today" and use the quote for the price.
    q_override = None
    try:
        pp, pt = (quote or {}).get("preMarketPrice"), (quote or {}).get("preMarketTime")
        if pp and pt:
            ptime = datetime.fromtimestamp(float(pt), ET)
            if ptime.date() > latest:
                q_override = (float(pp), ptime)
                latest = ptime.date()
    except Exception:
        q_override = None

    ddates = np.array(daily.index.date)
    prior = daily[ddates < latest]
    if len(prior) < 20:
        return None
    prev_close = prior["Close"].iloc[-1]

    if q_override:
        price, last_bar = q_override
    elif has_m1:
        price, last_bar = m1["Close"].iloc[-1], m1.index[-1]
    elif has_m5:
        price, last_bar = m5["Close"].iloc[-1], m5.index[-1]
    else:
        price, last_bar = daily["Close"].iloc[-1], None
    day_pct = (price - prev_close) / prev_close * 100

    five_d_pct = (price - prior["Close"].iloc[-5]) / prior["Close"].iloc[-5] * 100
    high_20 = max(daily["High"].tail(20).max(), price)
    off_high_pct = (high_20 - price) / high_20 * 100

    # --- Volume: three bases, best one available is used for the score ------
    avg_vol_20 = prior["Volume"].tail(20).mean()
    today_row = daily[ddates == latest]
    rv_daily = (today_row["Volume"].iloc[-1] / avg_vol_20
                if len(today_row) and avg_vol_20 > 0 else np.nan)

    reg5 = pre5 = None
    if has_m5:
        mins5 = minutes_of_day(m5.index)
        reg5 = m5[(mins5 >= REG_START) & (mins5 < REG_END)]
        pre5 = m5[(mins5 >= PRE_START) & (mins5 < REG_START)]
    rv_tod = same_time_rel_volume(complete_bars(reg5, 5, now), latest)

    # --- Pre-market (latest date) -----------------------------------------
    # Price/volume come from 1-minute bars (fresher; Yahoo posts 5-minute bars late),
    # falling back to 5-minute bars. Relative volume needs the 5-minute history.
    pm_last = pm_pct = pm_vol = pm_high = pm_low = np.nan
    pm_rv = np.nan
    pm_date = None
    today_pre = None
    if has_m1:
        pm1 = m1[(np.array(m1.index.date) == latest)
                 & (minutes_of_day(m1.index) >= PRE_START) & (minutes_of_day(m1.index) < REG_START)]
        if not pm1.empty:
            today_pre = pm1
    pre_c = complete_bars(pre5, 5, now)
    if today_pre is None and pre_c is not None and not pre_c.empty:
        p5 = pre_c[np.array(pre_c.index.date) == latest]
        if not p5.empty:
            today_pre = p5
    if today_pre is not None:
        pm_date = latest
        pm_last = float(today_pre["Close"].iloc[-1])
        pm_pct = (pm_last - prev_close) / prev_close * 100
        pm_vol = float(today_pre["Volume"].sum())
        if pm_vol == 0:  # Yahoo often reports 0 volume for extended-hours bars
            pm_vol = np.nan
        pm_high = float(today_pre["High"].max())
        pm_low = float(today_pre["Low"].min())
    if pre_c is not None and not pre_c.empty:
        pm_rv = same_time_rel_volume(pre_c, latest)

    if pd.notna(rv_tod):
        rel_vol, basis = rv_tod, "Same-time"
    elif pd.notna(pm_rv):
        rel_vol, basis = pm_rv, "Pre-market"
    elif pd.notna(rv_daily):
        rel_vol, basis = rv_daily, "Daily"
    else:
        rel_vol, basis = 0.0, "n/a"

    # --- 1-minute volume and intraday VWAP ---------------------------------
    vol_1m = rel_1m = vwap_today = None
    if has_m1:
        d1 = np.array(m1.index.date)
        mins1 = minutes_of_day(m1.index)
        reg1 = m1[(d1 == latest) & (mins1 >= REG_START) & (mins1 < REG_END)]
        pre1 = m1[(d1 == latest) & (mins1 >= PRE_START) & (mins1 < REG_START)]
        bars = reg1 if len(reg1) > 2 else pre1
        if len(bars) > 2:
            done = bars["Volume"].iloc[:-1]  # newest bar is still filling in
            vol_1m = int(done.iloc[-1])
            rel_1m = round(done.iloc[-1] / done.mean(), 2) if done.mean() > 0 else 0.0
        if len(reg1) and reg1["Volume"].sum() > 0:
            typical = (reg1["High"] + reg1["Low"] + reg1["Close"]) / 3
            vwap_today = float((typical * reg1["Volume"]).sum() / reg1["Volume"].sum())

    support_5m = resistance_5m = None
    if reg5 is not None and len(reg5) >= 20:
        recent = reg5.tail(80)
        support_5m = float(recent["Low"].min())
        resistance_5m = float(recent["High"].max())

    # Classic floor pivots from the previous session.
    pr = prior.iloc[-1]
    pivot = (pr["High"] + pr["Low"] + pr["Close"]) / 3
    r1, s1 = 2 * pivot - pr["Low"], 2 * pivot - pr["High"]

    last15 = daily.tail(15)
    high_vol_level = last15.loc[last15["Volume"].idxmax(), "Close"]
    last10 = daily.tail(10)
    vwap_10d = (last10["Close"] * last10["Volume"]).sum() / last10["Volume"].sum()

    close = daily["Close"]
    sma20 = close.rolling(20).mean().iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else np.nan

    return {
        "Ticker": ticker,
        "Price": price,
        "Day %": day_pct,
        "Rel Volume": rel_vol,
        "RV Basis": basis,
        "1Min Vol": vol_1m,
        "Rel 1Min Vol": rel_1m,
        "5D %": five_d_pct,
        "RSI": rsi_wilder(close),
        "Off 20D High %": off_high_pct,
        "PM Date": pm_date,
        "PM Source": "Bars" if pm_date else None,
        "Market State": None,
        "PM Last": pm_last,
        "PM %": pm_pct,
        "PM Volume": pm_vol,
        "PM Rel Vol": pm_rv,
        "PM High": pm_high,
        "PM Low": pm_low,
        "Support (5m)": support_5m,
        "Resistance (5m)": resistance_5m,
        "S1": s1,
        "Pivot": pivot,
        "R1": r1,
        "High Vol Level": high_vol_level,
        "VWAP (today)": vwap_today,
        "VWAP (10D)": vwap_10d,
        "SMA 20": sma20,
        "SMA 50": sma50,
        "_last_bar": last_bar,
        "_from_quote": q_override is not None,
        "_d_last": daily.index[-1],
        "_m5_last": m5.index[-1] if has_m5 else None,
        "_m1_n": len(m1) if has_m1 else 0,
        "_m1_last": m1.index[-1] if has_m1 else None,
        "_q_pre_price": None,
        "_q_pre_time": None,
        "_latest": latest,
    }


def apply_quote(m: dict, q: dict, now) -> dict:
    """Merge Yahoo's quote fields: market state, and a pre-market price when the
    minute bars have nothing for today."""
    m["Market State"] = q.get("marketState")
    pp, pt, pc = q.get("preMarketPrice"), q.get("preMarketTime"), q.get("regularMarketPreviousClose")
    try:
        if pp and pt:
            ptime = datetime.fromtimestamp(float(pt), ET)
            m["_q_pre_price"] = float(pp)
            m["_q_pre_time"] = f"{ptime:%a %H:%M} ET"
            if ptime.date() == now.date() and pc and (m["PM Date"] is None or m["PM Date"] < ptime.date()):
                m["PM Last"] = float(pp)
                m["PM %"] = (float(pp) - float(pc)) / float(pc) * 100
                m["PM Date"] = ptime.date()
                m["PM Source"] = "Yahoo quote"
                for k in ("PM Volume", "PM Rel Vol", "PM High", "PM Low"):
                    m[k] = np.nan  # the old bars are from an earlier session; don't mix them in
    except Exception:
        pass
    return m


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
        quote = _safe(load_quote, ticker) or {}
        metrics = compute_metrics(ticker, daily, m5, m1, quote=quote)
        if metrics is None:
            return None, {}, None, "Not enough price history (need 20+ daily bars)."
        metrics = apply_quote(metrics, quote, datetime.now(ET))
        return metrics, load_fundamentals(ticker), to_et(daily), None
    except Exception as e:  # network / bad ticker
        return None, {}, None, str(e)


def fetch_all(tickers: list) -> dict:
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
    return {"rows": rows, "funds": funds, "dailies": dailies, "errors": errors,
            "time": datetime.now(ET), "tickers": list(tickers)}


# ----------------------------------------------------------------------------
# Backtest of the bounce score (daily data)
# ----------------------------------------------------------------------------
def backtest(daily_by_ticker: dict, w: dict):
    """Does a higher score precede better next-day / 5-day returns?
    Returns (summary DataFrame, stats dict) or (None, reason)."""
    frames = []
    for tkr, d in daily_by_ticker.items():
        if d is None or d.empty or len(d) < 60:
            continue
        c, h, v = d["Close"], d["High"], d["Volume"]
        f = pd.DataFrame({
            "Day %": c.pct_change() * 100,
            "Rel Volume": v / v.rolling(20).mean().shift(1),
            "Off 20D High %": (h.rolling(20).max() - c) / h.rolling(20).max() * 100,
            "5D %": c.pct_change(5) * 100,
            "fwd1": (c.shift(-1) / c - 1) * 100,
            "fwd5": (c.shift(-5) / c - 1) * 100,
        })
        f["Ticker"] = tkr
        frames.append(f.replace([np.inf, -np.inf], np.nan).dropna(subset=["Day %", "Rel Volume", "Off 20D High %", "5D %"]))
    if not frames:
        return None, "Not enough history to backtest."
    allr = pd.concat(frames)
    allr["score"] = bounce_score(allr, w)
    allr = allr[allr["fwd1"].notna()]
    if len(allr) < 100:
        return None, "Not enough data points to backtest."

    labels = ["Q1 (lowest scores)", "Q2", "Q3", "Q4", "Q5 (highest scores)"]
    allr["bucket"] = pd.qcut(allr["score"].rank(method="first"), 5, labels=labels)

    def summarize(g):
        return pd.Series({
            "Days": len(g),
            "Avg next-day %": g["fwd1"].mean(),
            "Win rate % (next day)": (g["fwd1"] > 0).mean() * 100,
            "Avg 5-day %": g["fwd5"].mean(),
        })

    summary = allr.groupby("bucket", observed=True).apply(summarize, include_groups=False)
    base = summarize(allr)
    summary.loc["All days"] = base
    summary.index.name = "Score bucket"
    corr = allr["score"].rank().corr(allr["fwd1"].rank())
    top = summary.loc[labels[-1], "Avg next-day %"]
    return summary.reset_index(), {
        "corr": corr, "top": top, "base": base["Avg next-day %"],
        "n": len(allr), "tickers": sorted(allr["Ticker"].unique()),
    }


# ----------------------------------------------------------------------------
# Alerts
# ----------------------------------------------------------------------------
def evaluate_alerts(df: pd.DataFrame, rules: dict) -> dict:
    """Tickers where every enabled rule is true -> short description."""
    if not any(v is not None for v in rules.values()):
        return {}
    hits = {}
    for _, r in df.iterrows():
        ok = True
        if rules["rsi"] is not None:
            ok &= bool(pd.notna(r["RSI"]) and r["RSI"] <= rules["rsi"])
        if rules["relvol"] is not None:
            ok &= bool(pd.notna(r["Rel Volume"]) and r["Rel Volume"] >= rules["relvol"])
        if rules["drop"] is not None:
            ok &= bool(pd.notna(r["Day %"]) and r["Day %"] <= rules["drop"])
        if ok:
            hits[r["Ticker"]] = (f"{r['Ticker']}: ${r['Price']:.2f}, day {r['Day %']:+.1f}%, "
                                 f"RSI {r['RSI']:.0f}, rel vol {r['Rel Volume']:.1f}x")
    return hits


def send_ntfy(topic: str, title: str, message: str):
    """Optional phone push via the free ntfy.sh service. Failures are ignored."""
    topic = re.sub(r"[^A-Za-z0-9_-]", "", topic or "")
    if not topic:
        return
    try:
        requests.post(f"https://ntfy.sh/{topic}", data=message.encode("utf-8"),
                      headers={"Title": title}, timeout=5)
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Watchlist callbacks
# ----------------------------------------------------------------------------
def _save_watchlist():
    name = st.session_state.get("wl_name", "").strip()[:40]
    if name:
        st.session_state["watchlists"][name] = parse_tickers(st.session_state["tickers_text"])[:MAX_TICKERS]


def _load_watchlist():
    name = st.session_state.get("wl_pick")
    wl = st.session_state["watchlists"].get(name)
    if wl:
        st.session_state["tickers_text"] = ", ".join(wl)


def _delete_watchlist():
    name = st.session_state.get("wl_pick")
    st.session_state["watchlists"].pop(name, None)
    st.session_state.pop("wl_pick", None)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.title("📈 Intraday Stock Comparator")
st.caption("Momentum, same-time volume, pre-market activity, key levels and fundamentals side by side. "
           "Educational use only, not financial advice.")

st.session_state.setdefault("watchlists", {})
if "tickers_text" not in st.session_state:
    initial = parse_tickers(st.query_params.get("tickers", ""))[:MAX_TICKERS]
    st.session_state["tickers_text"] = ", ".join(initial) or "NVDA, AMD, INTC"

with st.sidebar:
    st.header("Settings")
    st.text_input("Tickers (comma separated)", key="tickers_text")
    tickers = parse_tickers(st.session_state["tickers_text"])
    if len(tickers) > MAX_TICKERS:
        st.warning(f"Showing the first {MAX_TICKERS} tickers.")
        tickers = tickers[:MAX_TICKERS]
    if tickers:
        st.query_params["tickers"] = ",".join(tickers)  # bookmark the page to remember them

    with st.expander("Bounce score weights"):
        weights = {
            "vol": st.slider("Relative volume", 0, 60, 30),
            "drop": st.slider("Today's drop", 0, 20, 5),
            "high": st.slider("Distance below 20D high", 0.0, 5.0, 1.2, 0.1),
            "fiveday": st.slider("5-day decline", 0.0, 5.0, 1.5, 0.1),
        }
        st.caption("A simple heuristic, not a prediction. Higher means heavier volume on a bigger pullback.")

    with st.expander("Watchlists"):
        st.text_input("Name", key="wl_name", placeholder="e.g. Semiconductors")
        st.button("Save current tickers", key="wl_save", on_click=_save_watchlist, width="stretch")
        wls = st.session_state["watchlists"]
        if wls:
            st.selectbox("Saved watchlists", list(wls), key="wl_pick")
            c1, c2 = st.columns(2)
            c1.button("Load", key="wl_load", on_click=_load_watchlist, width="stretch")
            c2.button("Delete", key="wl_del", on_click=_delete_watchlist, width="stretch")
            st.download_button("Export watchlists", json.dumps(wls, indent=2),
                               file_name="watchlists.json", mime="application/json", width="stretch")
        up = st.file_uploader("Import watchlists (.json)", type="json", key="wl_up")
        if up is not None and st.session_state.get("wl_last_upload") != (up.name, up.size):
            try:
                data = json.load(up)
                for k, v in (data or {}).items():
                    if isinstance(v, list):
                        st.session_state["watchlists"][str(k)[:40]] = parse_tickers(",".join(map(str, v)))[:MAX_TICKERS]
            except Exception:
                st.warning("Could not read that file.")
            st.session_state["wl_last_upload"] = (up.name, up.size)
        st.caption("Saved lists last for this browser session; use Export to keep them. "
                   "Your current tickers are also stored in the page link, so a bookmark remembers them.")

    with st.expander("Alerts"):
        alerts_on = st.checkbox("Enable alerts", value=False)
        use_rsi = st.checkbox("RSI at or below", value=True)
        rsi_lim = st.number_input("RSI limit", 1, 99, 30, label_visibility="collapsed")
        use_rv = st.checkbox("Relative volume at or above", value=True)
        rv_lim = st.number_input("Rel volume limit", 0.5, 20.0, 1.5, 0.1, label_visibility="collapsed")
        use_drop = st.checkbox("Day % at or below", value=False)
        drop_lim = st.number_input("Day % limit", -50.0, 0.0, -3.0, 0.5, label_visibility="collapsed")
        ntfy_topic = st.text_input("Phone alerts (ntfy topic, optional)", type="password")
        st.caption("An alert fires when ALL ticked rules are true. Alerts only work while this page is open "
                   "(turn on auto-refresh). For phone alerts, install the free ntfy app, subscribe to a "
                   "hard-to-guess topic name, and type the same name here.")
    alert_rules = {
        "rsi": float(rsi_lim) if use_rsi else None,
        "relvol": float(rv_lim) if use_rv else None,
        "drop": float(drop_lim) if use_drop else None,
    }

    auto_refresh = st.checkbox("Auto-refresh every 60 seconds", value=False)

    analyze = st.button("🔍 Analyze", type="primary", width="stretch")
    if st.button("🔄 Force refresh", width="stretch"):
        st.cache_data.clear()
        analyze = True

if not tickers:
    st.warning("Enter at least one ticker.")
    st.stop()

if analyze:
    with st.spinner(f"Fetching {len(tickers)} ticker(s)..."):
        st.session_state["analysis"] = fetch_all(tickers)

if not st.session_state.get("analysis"):
    st.info("Enter tickers on the left and click **Analyze**.")
    st.stop()


# ----------------------------------------------------------------------------
# Results (a fragment, so auto-refresh updates just this part of the page)
# ----------------------------------------------------------------------------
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


def render_results():
    state = st.session_state["analysis"]
    if auto_refresh:  # fetches are cached for 60s, so this is cheap between ticks
        state = fetch_all(state["tickers"])
        st.session_state["analysis"] = state

    for tkr, err in state["errors"].items():
        st.warning(f"**{tkr}**: {err}")
    if not state["rows"]:
        st.error("No data retrieved. Check the tickers and try again.")
        return

    df = pd.DataFrame(state["rows"])
    df["Bounce Score"] = bounce_score(df, weights)
    df = df.sort_values("Bounce Score", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", df.index + 1)

    # --- Market status and data freshness ---
    now = datetime.now(ET)
    states = df["Market State"].dropna()
    yahoo_state = states.mode().iloc[0] if len(states) else None
    session = {"PRE": "Pre-market", "REGULAR": "Open", "POST": "After-hours", "POSTPOST": "After-hours",
               "PREPRE": "Closed", "CLOSED": "Closed"}.get(yahoo_state) or market_session(now)
    bars = df["_last_bar"].dropna()
    if len(bars):
        newest = bars.max()
        age = (now - newest).total_seconds() / 60
        msg = f"**{session}** · newest price bar {newest:%a %H:%M} ET ({fmt_age(age)})"
        today_et = now.date()
        no_today = now.weekday() < 5 and df["_latest"].max() < today_et
        if session in ("Pre-market", "Open", "After-hours") and no_today:
            st.warning(msg + f". Yahoo has no bars for today ({today_et:%b %d}) yet, so everything below "
                       f"is from the last session ({df['_latest'].max():%b %d}). Pre-market data often "
                       "appears several minutes after 4:00 ET, and thinly traded stocks may have none until "
                       "later. Click Force refresh in a few minutes. If today is a market holiday, this is expected.")
        elif session in ("Pre-market", "Open", "After-hours") and age > 20:
            st.warning(msg + ". Data looks stale: the market may be closed (holiday or early close) "
                       "or Yahoo is delayed.")
        elif session.startswith("Closed"):
            st.info(msg + ". Market is closed, so this shows the most recent session.")
        else:
            st.success(msg)
    else:
        st.info(f"**{session}** · no intraday bars were returned, so prices come from daily data.")

    if df["_from_quote"].any():
        st.info("Prices are from Yahoo's live pre-market quote because its minute bars haven't updated for "
                "today. Volume, RSI and levels come from earlier sessions, and today's volume shows as n/a.")

    # --- Alerts ---
    if alerts_on:
        hits = evaluate_alerts(df, alert_rules)
        previous = st.session_state.get("alerted", set())
        for tkr, text in hits.items():
            st.warning(f"🔔 **Alert** {text}")
            if tkr not in previous:
                st.toast(f"Alert: {text}", icon="🔔")
                send_ntfy(ntfy_topic, f"Stock alert {tkr}", text)
        st.session_state["alerted"] = set(hits)

    top = df.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top candidate", top["Ticker"], f"score {top['Bounce Score']:.1f}", delta_color="off")
    c2.metric("Price", f"${top['Price']:.2f}", f"{top['Day %']:+.2f}%")
    c3.metric("RSI (14)", f"{top['RSI']:.0f}" if pd.notna(top["RSI"]) else "n/a")
    c4.metric("Rel. volume", f"{top['Rel Volume']:.2f}x", top["RV Basis"], delta_color="off")

    tab_compare, tab_pre, tab_levels, tab_news, tab_charts, tab_bt = st.tabs(
        ["📊 Comparison", "🌅 Pre-market", "📍 Levels", "📰 News & fundamentals", "📈 Charts", "🧪 Backtest"]
    )

    with tab_compare:
        st.dataframe(
            style_main(df[["Rank", "Ticker", "Price", "Day %", "Rel Volume", "RV Basis", "1Min Vol",
                           "Rel 1Min Vol", "5D %", "RSI", "Bounce Score"]]),
            width="stretch", hide_index=True,
        )
        st.caption("Rel Volume compares volume so far today with the average at the same time of day over the "
                   "last 20 sessions ('Same-time'). Before the open it uses pre-market volume, and falls back "
                   "to full-day volume only if intraday data is missing. RSI shading: green ≤ 30, red ≥ 70.")

    with tab_pre:
        pm = df[["Ticker", "PM Date", "PM Source", "PM Last", "PM %", "PM Volume", "PM Rel Vol", "PM High", "PM Low"]].copy()
        pm["PM Date"] = pm["PM Date"].map(lambda d: f"{d:%b %d}" if pd.notna(d) else None)
        if pm["PM Last"].isna().all():
            st.info("No pre-market bars were found for the latest session. Yahoo's pre-market data is "
                    "often thin or missing for less-traded stocks, and early in the morning it can lag.")
        st.dataframe(
            pm.style.format({"PM Last": "{:.2f}", "PM %": "{:+.2f}", "PM Volume": "{:,.0f}",
                             "PM Rel Vol": "{:.2f}", "PM High": "{:.2f}", "PM Low": "{:.2f}"}, na_rep="N/A"),
            width="stretch", hide_index=True,
        )
        st.caption("Pre-market is 4:00-9:30 ET on the latest session, measured against the previous close. "
                   "PM Rel Vol compares with the average pre-market volume at the same time on prior days. "
                   "Pre-market volumes are small, so these ratios jump around.")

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
        st.caption("Shown as N/A when Yahoo has no current data for that field. "
                   "Earnings dates within a few days can swamp technical signals.")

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
            rebased = pd.DataFrame({t: state["dailies"][t]["Close"] for t in df["Ticker"]}).dropna().tail(60)
            rebased = rebased / rebased.iloc[0] * 100
            cmp_fig = go.Figure([go.Scatter(x=rebased.index, y=rebased[c], name=c) for c in rebased.columns])
            cmp_fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0),
                                  title="Relative performance, last 60 sessions (start = 100)")
            st.plotly_chart(cmp_fig, width="stretch")

    with tab_bt:
        st.write("Does a higher bounce score actually come before better returns? This replays the score on "
                 "two years of daily history for the tickers above (using your current weights) and compares "
                 "what happened over the next day and the next five days.")
        if st.button("Run backtest", key="bt_run"):
            with st.spinner("Loading two years of history..."):
                with ThreadPoolExecutor(max_workers=6) as pool:
                    longs = dict(zip(df["Ticker"], pool.map(
                        lambda t: to_et(_safe(load_long_daily, t)), df["Ticker"])))
            summary, stats = backtest(longs, weights)
            st.session_state["bt"] = {"summary": summary, "stats": stats, "weights": dict(weights)}
        bt = st.session_state.get("bt")
        if bt:
            if bt["summary"] is None:
                st.warning(bt["stats"])
            else:
                s, stt = bt["summary"], bt["stats"]
                if bt["weights"] != dict(weights):
                    st.caption("⚠️ Weights changed since this backtest ran. Run it again to update.")
                st.dataframe(
                    s.style.format({"Days": "{:,.0f}", "Avg next-day %": "{:+.3f}",
                                    "Win rate % (next day)": "{:.1f}", "Avg 5-day %": "{:+.3f}"}),
                    width="stretch", hide_index=True)
                bar = go.Figure(go.Bar(x=s["Score bucket"][:-1], y=s["Avg next-day %"][:-1]))
                bar.add_hline(y=stt["base"], line_dash="dot", annotation_text="all days")
                bar.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0),
                                  title="Average next-day return by score bucket (%)")
                st.plotly_chart(bar, width="stretch")
                st.write(
                    f"Top-fifth score days averaged **{stt['top']:+.2f}%** the next day vs "
                    f"**{stt['base']:+.2f}%** across all days ({stt['n']:,} ticker-days, "
                    f"{', '.join(stt['tickers'])}). Rank correlation between score and next-day return: "
                    f"**{stt['corr']:+.3f}** (near 0 means little relationship).")
                st.caption("Read with care: this is in-sample on a few tickers, ignores trading costs and "
                           "slippage, enters at the close of the signal day, and uses full-day volume (the live "
                           "score uses same-time volume). Small differences are usually noise.")

    with st.expander("Data diagnostics (what Yahoo returned)"):
        dg = pd.DataFrame(state["rows"])[["Ticker", "_d_last", "_m5_last", "_m1_n", "_m1_last",
                                          "Market State", "_q_pre_price", "_q_pre_time"]]
        dg.columns = ["Ticker", "Newest daily bar", "Newest 5m bar", "1m bars returned", "Newest 1m bar",
                      "Yahoo market state", "Yahoo pre-mkt price", "Yahoo pre-mkt time"]
        st.dataframe(dg.astype(str), width="stretch", hide_index=True)
        st.caption("If 'Newest 1m bar' is old while the market is open, Yahoo isn't sending minute bars "
                   "right now. Send a screenshot of this table if something looks wrong.")

    st.download_button("⬇️ Download results (CSV)",
                       df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_csv(index=False).encode(),
                       file_name=f"comparison_{state['time']:%Y%m%d_%H%M}.csv", mime="text/csv")
    st.caption(f"Data fetched {state['time']:%Y-%m-%d %H:%M} ET. Prices from Yahoo Finance may be delayed. "
               f"App version: {APP_VERSION}")


st.fragment(run_every=60 if auto_refresh else None)(render_results)()
