from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(
    page_title="Nifty 50 Reversal Scanner",
    page_icon="📈",
    layout="wide",
)

# Nifty 50 constituents (NSE symbols; list snapshot: 28 Oct 2026).
# Yahoo Finance symbols use the .NS suffix.
STOCKS = [
    ("Adani Enterprises", "ADANIENT"),
    ("Adani Ports", "ADANIPORTS"),
    ("Apollo Hospitals", "APOLLOHOSP"),
    ("Asian Paints", "ASIANPAINT"),
    ("Axis Bank", "AXISBANK"),
    ("BSE", "BSE"),
    ("Bajaj Auto", "BAJAJ-AUTO"),
    ("Bajaj Finance", "BAJFINANCE"),
    ("Bajaj Finserv", "BAJAJFINSV"),
    ("Bharat Electronics", "BEL"),
    ("Bharti Airtel", "BHARTIARTL"),
    ("Cipla", "CIPLA"),
    ("Coal India", "COALINDIA"),
    ("Dr. Reddy's Laboratories", "DRREDDY"),
    ("Eicher Motors", "EICHERMOT"),
    ("Eternal", "ETERNAL"),
    ("Grasim Industries", "GRASIM"),
    ("HCL Technologies", "HCLTECH"),
    ("HDFC Bank", "HDFCBANK"),
    ("HDFC Life", "HDFCLIFE"),
    ("Hindalco", "HINDALCO"),
    ("Hindustan Unilever", "HINDUNILVR"),
    ("ICICI Bank", "ICICIBANK"),
    ("ITC", "ITC"),
    ("Infosys", "INFY"),
    ("InterGlobe Aviation", "INDIGO"),
    ("JSW Steel", "JSWSTEEL"),
    ("Jio Financial Services", "JIOFIN"),
    ("Kotak Mahindra Bank", "KOTAKBANK"),
    ("Larsen & Toubro", "LT"),
    ("Mahindra & Mahindra", "M&M"),
    ("Maruti Suzuki", "MARUTI"),
    ("Max Healthcare", "MAXHEALTH"),
    ("NTPC", "NTPC"),
    ("Nestle India", "NESTLEIND"),
    ("ONGC", "ONGC"),
    ("Power Grid", "POWERGRID"),
    ("Reliance Industries", "RELIANCE"),
    ("SBI Life Insurance", "SBILIFE"),
    ("Shriram Finance", "SHRIRAMFIN"),
    ("State Bank of India", "SBIN"),
    ("Sun Pharma", "SUNPHARMA"),
    ("Tata Consultancy Services", "TCS"),
    ("Tata Consumer Products", "TATACONSUM"),
    ("Tata Motors Passenger Vehicles", "TMPV"),
    ("Tata Steel", "TATASTEEL"),
    ("Tech Mahindra", "TECHM"),
    ("Titan", "TITAN"),
    ("Trent", "TRENT"),
    ("UltraTech Cement", "ULTRACEMCO"),
]

IST = ZoneInfo("Asia/Kolkata")


def completed_intraday_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only fully closed 5-minute candles, with timestamps in IST."""
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    frame.index = frame.index.tz_convert(IST)
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    frame = frame[required].apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    now = pd.Timestamp.now(tz=IST)
    # Yahoo timestamps 5-minute bars at their opening time; exclude an unfinished bar.
    return frame[(frame.index + pd.Timedelta(minutes=5)) <= now]


@st.cache_data(ttl=30, show_spinner=False)
def load_history(symbol: str) -> pd.DataFrame:
    ticker = yf.Ticker(f"{symbol}.NS")
    raw = ticker.history(period="5d", interval="5m", auto_adjust=False, prepost=False)
    return completed_intraday_candles(raw)


@st.cache_data(ttl=60, show_spinner=False)
def load_previous_close(symbol: str):
    try:
        daily = yf.Ticker(f"{symbol}.NS").history(period="5d", interval="1d", auto_adjust=False)
        if daily is None or daily.empty:
            return None
        values = pd.to_numeric(daily["Close"], errors="coerce").dropna()
        return float(values.iloc[-1]) if len(values) else None
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def get_nifty_breadth() -> dict:
    advances = declines = unchanged = missing = 0
    for _, symbol in STOCKS:
        previous_close = load_previous_close(symbol)
        candles = load_history(symbol)
        if previous_close is None or candles.empty:
            missing += 1
            continue
        ltp = float(candles["Close"].iloc[-1])
        tolerance = max(previous_close * 0.00005, 0.01)
        if ltp > previous_close + tolerance:
            advances += 1
        elif ltp < previous_close - tolerance:
            declines += 1
        else:
            unchanged += 1
    ratio = advances / declines if declines else (float("inf") if advances else None)
    return {"advances": advances, "declines": declines, "unchanged": unchanged,
            "missing": missing, "ratio": ratio, "coverage": advances + declines + unchanged}


def combine_market_direction(ema: dict, breadth: dict) -> dict:
    ema_bias = ema.get("ema_direction", ema.get("direction", "UNAVAILABLE"))
    a, d = breadth["advances"], breadth["declines"]
    if breadth["coverage"] < 40:
        direction, reason = "UNAVAILABLE", "Insufficient Nifty 50 breadth coverage (need at least 40 constituents)"
    elif ema_bias == "BULLISH" and a > d:
        direction, reason = "BULLISH", "EMA trend bullish and Nifty 50 advances exceed declines"
    elif ema_bias == "BEARISH" and d > a:
        direction, reason = "BEARISH", "EMA trend bearish and Nifty 50 declines exceed advances"
    else:
        direction, reason = "MIXED / SIDEWAYS", "EMA trend and constituent breadth do not confirm the same direction"
    return {**ema, "ema_direction": ema_bias, "direction": direction, "breadth": breadth, "reason": reason}


@st.cache_data(ttl=30, show_spinner=False)
def get_nifty_direction() -> dict:
    """Classify NIFTY 50 intraday trend from closed 5-minute index candles."""
    try:
        raw = yf.Ticker("^NSEI").history(
            period="5d", interval="5m", auto_adjust=False, prepost=False
        )
        candles = completed_intraday_candles(raw)
        if len(candles) < 50:
            return {"direction": "UNAVAILABLE", "close": None, "ema20": None, "ema50": None,
                    "candle_time": "—", "reason": "Not enough completed Nifty 5-minute candles"}
        close = candles["Close"]
        ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
        ema50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
        last_close = float(close.iloc[-1])
        candle_time = (candles.index[-1] + pd.Timedelta(minutes=5)).strftime("%d %b %Y %H:%M:%S")
        if last_close > ema20 and ema20 > ema50:
            direction = "BULLISH"
        elif last_close < ema20 and ema20 < ema50:
            direction = "BEARISH"
        else:
            direction = "SIDEWAYS"
        return {"ema_direction": direction, "direction": direction, "close": round(last_close, 2),
                "ema20": round(float(ema20), 2), "ema50": round(float(ema50), 2),
                "candle_time": candle_time, "reason": "5-minute close vs EMA 20 and EMA 50"}
    except Exception as exc:
        return {"direction": "UNAVAILABLE", "close": None, "ema20": None, "ema50": None,
                "candle_time": "—", "reason": f"Nifty index feed unavailable ({type(exc).__name__})"}


def scan_stock(name: str, symbol: str, nifty_direction: str) -> dict:
    detected_at = datetime.now(IST)
    base = {
        "Stock": name, "Symbol": symbol, "Signal Name": "—", "Signal": "NO SIGNAL",
        "Nifty Direction": nifty_direction, "Reversal": "—", "Freshness": "—",
        "Signal Time (IST)": "—", "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
        "Signal Age (min)": None, "Entry": None, "Stop Loss": None, "Exit / Target (1:2)": None,
        "Position Size (shares)": 0, "Planned Risk (₹)": 0.0, "LTP": None,
        "Reason": "No confirmed reversal pattern on the latest completed 5-minute candles",
    }
    try:
        candles = load_history(symbol)
        if len(candles) < 4:
            base["Signal"] = "NO DATA"
            base["Reason"] = "Not enough completed 5-minute candles"
            return base
        a, b, current, last = [candles.iloc[i] for i in (-4, -3, -2, -1)]
        stamp = candles.index[-1] + pd.Timedelta(minutes=5)
        age = max(0.0, (pd.Timestamp.now(tz=IST) - stamp).total_seconds() / 60)
        base["Signal Time (IST)"] = stamp.strftime("%d %b %Y %H:%M:%S")
        base["Signal Age (min)"] = round(age, 1)
        base["Freshness"] = "FRESH" if age <= 10 else "STALE"

        def ohlc(row):
            return tuple(map(float, (row["Open"], row["High"], row["Low"], row["Close"])))

        o1, h1, l1, c1 = ohlc(current)
        o2, h2, l2, c2 = ohlc(last)
        oa, ha, la, ca = ohlc(b)
        body1, body2 = abs(c1-o1), abs(c2-o2)
        bullish_engulf = c1 < o1 and c2 > o2 and o2 <= c1 and c2 >= o1
        bearish_engulf = c1 > o1 and c2 < o2 and o2 >= c1 and c2 <= o1
        first_body = abs(ca-oa)
        morning_star = ca < oa and first_body > 0 and body1 <= 0.5*first_body and c2 > o2 and c2 > (oa+ca)/2
        evening_star = ca > oa and first_body > 0 and body1 <= 0.5*first_body and c2 < o2 and c2 < (oa+ca)/2
        candle_range = max(h2-l2, 0.000001)
        upper_wick = h2-max(o2,c2)
        lower_wick = min(o2,c2)-l2
        small_body = body2 <= 0.35*candle_range
        hammer = small_body and lower_wick >= 2*max(body2,0.000001) and upper_wick <= max(body2,0.000001) and last["Close"] < a["Close"]
        shooting_star = small_body and upper_wick >= 2*max(body2,0.000001) and lower_wick <= max(body2,0.000001) and last["Close"] > a["Close"]

        setup = None
        if bullish_engulf:
            setup = ("Bullish Engulfing", "BUY", min(l1,l2), "Two-candle bullish engulfing reversal")
        elif bearish_engulf:
            setup = ("Bearish Engulfing", "SELL", max(h1,h2), "Two-candle bearish engulfing reversal")
        elif morning_star:
            setup = ("Morning Star", "BUY", min(la,l1,l2), "Three-candle bullish reversal")
        elif evening_star:
            setup = ("Evening Star", "SELL", max(ha,h1,h2), "Three-candle bearish reversal")
        elif hammer:
            setup = ("Hammer", "BUY", l2, "Hammer after a short-term decline")
        elif shooting_star:
            setup = ("Shooting Star", "SELL", h2, "Shooting star after a short-term rise")

        base["LTP"] = round(c2, 2)
        if setup is None:
            return base
        pattern, direction, stop, reason = setup
        base["Signal Name"] = pattern
        base["Reversal"] = "Bullish reversal" if direction == "BUY" else "Bearish reversal"
        allowed = "BULLISH" if direction == "BUY" else "BEARISH"
        if nifty_direction != allowed:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} filtered: Nifty is {nifty_direction}; only {allowed} aligned signals are allowed"
            return base
        entry = c2
        risk = abs(entry-stop)
        if risk <= 0:
            base["Signal"] = "INVALID SETUP"
            base["Reason"] = "Entry and pattern stop-loss are at the same price"
            return base
        qty = int(2000 // risk)
        if qty < 1:
            base["Signal"] = "POSITION SIZE TOO SMALL"
            base["Entry"] = round(entry,2)
            base["Stop Loss"] = round(stop,2)
            base["Reason"] = "One share would exceed the ₹2,000 planned-risk limit"
            return base
        target = entry + 2*risk if direction == "BUY" else entry - 2*risk
        base.update({
            "Signal": direction, "Entry": round(entry,2), "Stop Loss": round(stop,2),
            "Exit / Target (1:2)": round(target,2), "Position Size (shares)": qty,
            "Planned Risk (₹)": round(qty*risk,2), "Reason": reason,
        })
        return base
    except Exception as exc:
        base["Signal"] = "NO DATA"
        base["Reason"] = f"Yahoo Finance intraday data unavailable ({type(exc).__name__})"
        return base

st.markdown(
    """
    <style>
    @keyframes pulse-buy {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: .45; transform: scale(1.035); }
    }
    @keyframes pulse-sell {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: .4; transform: scale(1.035); }
    }
    .signal-buy {
        color: #087a3d; background: #e4f7ec; border: 1px solid #25a45e;
        border-radius: 10px; padding: 12px 16px; font-size: 20px;
        font-weight: 800; text-align: center; animation: pulse-buy 1s infinite;
    }
    .signal-sell {
        color: #b42318; background: #fde9e7; border: 1px solid #e0524d;
        border-radius: 10px; padding: 12px 16px; font-size: 20px;
        font-weight: 800; text-align: center; animation: pulse-sell 1s infinite;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 Nifty 50 Live 5-Minute Reversal Scanner")
st.caption("Engulfing · Hammer / Shooting Star · Morning / Evening Star | Closed 5-minute candles")

with st.sidebar:
    st.header("Scanner controls")
    st.caption("Data: Yahoo Finance · NSE symbols")
    refresh_seconds = st.selectbox("Auto-refresh", [30, 60, 120], index=1,
                                   format_func=lambda x: f"Every {x // 60} minute(s)" if x >= 60 else f"Every {x} seconds")
    if st.button("🔄 Refresh now", use_container_width=True):
        load_history.clear()
        st.rerun()
    st.caption("Three reversal patterns are scanned on fully closed 5-minute candles. EMA trend and Nifty 50 advance/decline breadth must agree before any signal is allowed. Confirmed signals stay visible for 10 minutes after first detection. Yahoo Finance may be delayed.")

st_autorefresh(interval=refresh_seconds * 1000, key="nifty50_engulfing_refresh")
now = datetime.now(IST)
st.write(f"**Last scan time (IST):** {now.strftime('%d %b %Y, %I:%M:%S %p')} · **Signal timeframe:** 5 minutes")

nifty = combine_market_direction(get_nifty_direction(), get_nifty_breadth())
st.subheader("Combined Nifty market direction")
breadth = nifty["breadth"]
ratio = breadth["ratio"]
ratio_text = f"{ratio:.2f}" if ratio is not None and ratio != float("inf") else ("∞" if ratio == float("inf") else "—")
cols = st.columns(5)
cols[0].metric("Combined direction", nifty["direction"])
cols[1].metric("EMA direction", nifty["ema_direction"])
cols[2].metric("Advances / Declines", f'{breadth["advances"]} / {breadth["declines"]}')
cols[3].metric("Nifty 50 A/D ratio", ratio_text)
cols[4].metric("Unchanged / Missing", f'{breadth["unchanged"]} / {breadth["missing"]}')
st.caption(f'Market rule: {nifty["reason"]}. Breadth compares each constituent LTP with its previous daily close. A/D ratio = advances ÷ declines.')
st.info("BUY signals are allowed only when EMA trend is bullish AND Nifty 50 advances exceed declines. SELL signals require bearish EMA trend AND more declines than advances. Mixed or insufficient data blocks both.")


rows = []
progress = st.progress(0, text="Scanning Nifty 50 stocks…")
for i, (name, symbol) in enumerate(STOCKS, start=1):
    rows.append(scan_stock(name, symbol, nifty["direction"]))
    progress.progress(i / len(STOCKS), text=f"Scanned {i} of {len(STOCKS)} stocks")
progress.empty()

result = pd.DataFrame(rows)

# Keep each confirmed alert visible for 10 minutes from its first detection,
# even after a later 5-minute candle replaces the engulfing pattern.
if "active_signal_alerts" not in st.session_state:
    st.session_state["active_signal_alerts"] = {}
active_alerts = st.session_state["active_signal_alerts"]
now_ist = datetime.now(IST)
for row in rows:
    if row["Signal"] in ("BUY", "SELL"):
        alert_key = (row["Symbol"], row["Signal Time (IST)"], row["Signal Name"], row["Signal"])
        if alert_key not in active_alerts:
            alert_row = dict(row)
            alert_row["Detected At (IST)"] = now_ist.strftime("%d %b %Y %H:%M:%S")
            active_alerts[alert_key] = {"row": alert_row, "detected_at": now_ist}
for key, alert in list(active_alerts.items()):
    if (now_ist - alert["detected_at"]).total_seconds() >= 600:
        del active_alerts[key]

active_rows = [dict(item["row"]) for item in active_alerts.values()]
active_result = pd.DataFrame(active_rows)
if active_result.empty:
    active_buys = pd.DataFrame()
    active_sells = pd.DataFrame()
else:
    active_buys = active_result[active_result["Signal"] == "BUY"]
    active_sells = active_result[active_result["Signal"] == "SELL"]
buys = result[result["Signal"] == "BUY"]
sells = result[result["Signal"] == "SELL"]
no_data = result[result["Signal"] == "NO DATA"]
fresh_buys = active_buys
fresh_sells = active_sells
stale_signals = result[(result["Signal"].isin(["BUY", "SELL"])) & (result["Freshness"] == "STALE")]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Nifty 50 stocks", len(STOCKS))
m2.metric("Active BUY alerts", len(fresh_buys))
m3.metric("Active SELL alerts", len(fresh_sells))
m4.metric("No data", len(no_data))
st.caption(f"Alerts remain on screen for 10 minutes from first detection, then expire automatically. Older pattern matches: {len(stale_signals)}.")

if not fresh_buys.empty or not fresh_sells.empty:
    st.subheader("🔔 Active reversal signals · 10-minute hold")
    active_display = pd.concat([fresh_buys, fresh_sells], ignore_index=True)
    st.dataframe(
        active_display[["Stock", "Signal Name", "Signal", "Signal Time (IST)", "Detected At (IST)", "Entry", "Stop Loss", "Exit / Target (1:2)", "Position Size (shares)", "Planned Risk (₹)"]],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No active reversal signals. Confirmed Nifty-aligned signals will remain visible for 10 minutes after detection.")

st.subheader("All Nifty 50 stocks")
show = st.selectbox("Show stocks", ["All", "BUY", "SELL", "FILTERED", "NO SIGNAL", "NO DATA", "INVALID SETUP", "POSITION SIZE TOO SMALL"])
view = result if show == "All" else result[result["Signal"] == show]
st.dataframe(
    view[["Stock", "Symbol", "Signal Name", "Signal", "Reversal", "Nifty Direction", "Signal Time (IST)", "Detected At (IST)", "Freshness", "Entry", "Stop Loss", "Exit / Target (1:2)", "Position Size (shares)", "Planned Risk (₹)", "Reason"]],
    use_container_width=True,
    hide_index=True,
)

with st.expander("Signal rules"):
    st.markdown(
        """
        **Three reversal patterns in one scanner**
        - Engulfing: latest candle's real body engulfs the previous candle's real body.
        - Hammer / Shooting Star: small body with a long lower / upper wick, plus a short-term prior-price-direction check.
        - Morning / Evening Star: three candles; small middle body and third candle closes beyond the first candle's midpoint.

        **Nifty direction filter**
        - Nifty BULLISH (5-minute close above EMA 20 and EMA 20 above EMA 50): BUY signals only.
        - Nifty BEARISH (5-minute close below EMA 20 and EMA 20 below EMA 50): SELL signals only.
        - SIDEWAYS or UNAVAILABLE: no trades are approved.

        **Trade plan**
        - Entry: close of the completed pattern candle.
        - Stop loss: pattern low for BUY or pattern high for SELL.
        - Exit / target: 1:2 risk/reward.
        - Position size: floor(₹2,000 divided by entry-to-stop distance), cash-equity shares.
        - Confirmed alerts remain visible for 10 minutes after first detection.
        """
    )

st.warning(
    "This scanner uses Yahoo Finance 5-minute intraday candles, which may be delayed, revised or unavailable and are not an exchange-grade real-time feed. "
    "Signals appear only after a 5-minute candle closes; auto-refresh checks for new data but cannot make the data feed real-time. Verify prices with your broker before acting. "
    "The 1:2 target is a calculated level, not a guaranteed outcome. This is a technical screening tool, not investment advice."
)
st.caption("Position size is cash-equity shares: floor(₹2,000 ÷ absolute Entry–SL distance). Planned risk excludes brokerage, taxes, slippage and gap risk. Derivatives require lot-size-aware sizing.")
