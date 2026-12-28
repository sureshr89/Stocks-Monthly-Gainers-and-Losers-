from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(
    page_title="Nifty 50 Live Engulfing Scanner",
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
        return {"direction": direction, "close": round(last_close, 2),
                "ema20": round(float(ema20), 2), "ema50": round(float(ema50), 2),
                "candle_time": candle_time, "reason": "5-minute close vs EMA 20 and EMA 50"}
    except Exception as exc:
        return {"direction": "UNAVAILABLE", "close": None, "ema20": None, "ema50": None,
                "candle_time": "—", "reason": f"Nifty index feed unavailable ({type(exc).__name__})"}


def scan_stock(name: str, symbol: str, nifty_direction: str) -> dict:
    detected_at = datetime.now(IST)
    base = {
        "Stock": name, "Symbol": symbol, "Signal": "NO SIGNAL", "Nifty Direction": nifty_direction,
        "Freshness": "—", "Signal Candle Time (IST)": "—",
        "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
        "Signal Age (min)": None, "Entry": None, "SL": None,
        "Target (1:2)": None, "Risk/Share": None, "Quantity (₹2k risk)": 0, "Planned Risk (₹)": 0.0, "LTP": None,
        "Reason": "Latest two completed 5-minute candles do not form an engulfing pattern",
    }
    try:
        candles = load_history(symbol)
        if len(candles) < 2:
            base["Signal"] = "NO DATA"
            base["Reason"] = "Fewer than two completed 5-minute candles returned by Yahoo Finance"
            return base

        first, second = candles.iloc[-2], candles.iloc[-1]
        bar_close_time = candles.index[-1] + pd.Timedelta(minutes=5)
        age_minutes = max(0.0, (pd.Timestamp.now(tz=IST) - bar_close_time).total_seconds() / 60)
        base["Signal Candle Time (IST)"] = bar_close_time.strftime("%d %b %Y %H:%M:%S")
        base["Signal Age (min)"] = round(age_minutes, 1)
        base["Freshness"] = "FRESH" if age_minutes <= 10 else "STALE"

        o1, h1, l1, c1 = map(float, (first["Open"], first["High"], first["Low"], first["Close"]))
        o2, h2, l2, c2 = map(float, (second["Open"], second["High"], second["Low"], second["Close"]))
        bullish = c1 < o1 and c2 > o2 and o2 <= c1 and c2 >= o1
        bearish = c1 > o1 and c2 < o2 and o2 >= c1 and c2 <= o1

        if bullish and nifty_direction != "BULLISH":
            base["Signal"] = "FILTERED"
            base["Reason"] = f"Bullish engulfing ignored: Nifty direction is {nifty_direction}, not BULLISH"
        elif bearish and nifty_direction != "BEARISH":
            base["Signal"] = "FILTERED"
            base["Reason"] = f"Bearish engulfing ignored: Nifty direction is {nifty_direction}, not BEARISH"

        elif bullish:
            entry, sl = c2, min(l1, l2)
            risk = entry - sl
            if risk > 0:
                qty = int(2000 // risk)
                base.update({"Signal": "BUY", "Entry": round(entry, 2), "SL": round(sl, 2),
                             "Target (1:2)": round(entry + 2 * risk, 2),
                             "Risk/Share": round(risk, 2), "Quantity (₹2k risk)": qty,
                             "Planned Risk (₹)": round(qty * risk, 2),
                             "Reason": "Confirmed bullish engulfing on two closed 5-minute candles"})
            else:
                base.update({"Signal": "INVALID SETUP", "Reason": "Entry is not above the two-candle low"})
        elif bearish:
            entry, sl = c2, max(h1, h2)
            risk = sl - entry
            if risk > 0:
                qty = int(2000 // risk)
                base.update({"Signal": "SELL", "Entry": round(entry, 2), "SL": round(sl, 2),
                             "Target (1:2)": round(entry - 2 * risk, 2),
                             "Risk/Share": round(risk, 2), "Quantity (₹2k risk)": qty,
                             "Planned Risk (₹)": round(qty * risk, 2),
                             "Reason": "Confirmed bearish engulfing on two closed 5-minute candles"})
            else:
                base.update({"Signal": "INVALID SETUP", "Reason": "Entry is not below the two-candle high"})

        base["LTP"] = round(c2, 2)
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

st.title("📈 Nifty 50 Live 5-Minute Engulfing Scanner")
st.caption("Intraday signals confirmed on closed 5-minute candles · Entry, two-candle stop-loss and 1:2 target")

with st.sidebar:
    st.header("Scanner controls")
    st.caption("Data: Yahoo Finance · NSE symbols")
    refresh_seconds = st.selectbox("Auto-refresh", [30, 60, 120], index=1,
                                   format_func=lambda x: f"Every {x // 60} minute(s)" if x >= 60 else f"Every {x} seconds")
    if st.button("🔄 Refresh now", use_container_width=True):
        load_history.clear()
        st.rerun()
    st.caption("Only fully closed 5-minute candles are evaluated. Confirmed signals stay visible for 10 minutes after first detection. Yahoo Finance may be delayed.")

st_autorefresh(interval=refresh_seconds * 1000, key="nifty50_engulfing_refresh")
now = datetime.now(IST)
st.write(f"**Last scan time (IST):** {now.strftime('%d %b %Y, %I:%M:%S %p')} · **Signal timeframe:** 5 minutes")

nifty = get_nifty_direction()
st.subheader("Nifty 50 market-direction filter")
bias_col1, bias_col2, bias_col3, bias_col4 = st.columns(4)
bias_col1.metric("Nifty direction", nifty["direction"])
bias_col2.metric("Nifty 5m close", f'₹{nifty["close"]:.2f}' if nifty["close"] is not None else "—")
bias_col3.metric("EMA 20", f'{nifty["ema20"]:.2f}' if nifty["ema20"] is not None else "—")
bias_col4.metric("EMA 50", f'{nifty["ema50"]:.2f}' if nifty["ema50"] is not None else "—")
st.caption(f'Nifty reference candle closed (IST): {nifty["candle_time"]} · Rule: BUY only when Nifty is BULLISH; SELL only when Nifty is BEARISH. SIDEWAYS or UNAVAILABLE blocks both.')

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
        alert_key = (row["Symbol"], row["Signal Candle Time (IST)"], row["Signal"])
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
    st.subheader("🔔 Active signals · 10-minute hold")
    alert_cols = st.columns(2)
    with alert_cols[0]:
        if fresh_buys.empty:
            st.info("No active BUY signal")
        else:
            for _, row in fresh_buys.iterrows():
                st.markdown(f'<div class="signal-buy">🟢 BUY · {row["Stock"]}</div>', unsafe_allow_html=True)
                st.caption(f'Entry ₹{row["Entry"]:.2f}  |  SL ₹{row["SL"]:.2f}  |  Target ₹{row["Target (1:2)"]:.2f}')
                st.caption(f'Candle closed: {row["Signal Candle Time (IST)"]} · First detected: {row["Detected At (IST)"]}')
    with alert_cols[1]:
        if fresh_sells.empty:
            st.info("No active SELL signal")
        else:
            for _, row in fresh_sells.iterrows():
                st.markdown(f'<div class="signal-sell">🔴 SELL · {row["Stock"]}</div>', unsafe_allow_html=True)
                st.caption(f'Entry ₹{row["Entry"]:.2f}  |  SL ₹{row["SL"]:.2f}  |  Target ₹{row["Target (1:2)"]:.2f}')
                st.caption(f'Candle closed: {row["Signal Candle Time (IST)"]} · First detected: {row["Detected At (IST)"]}')
else:
    st.info("No active signals. A new Nifty-aligned engulfing signal will remain visible for 10 minutes after detection.")

st.subheader("All Nifty 50 stocks")
show = st.selectbox("Show stocks", ["All", "BUY", "SELL", "FILTERED", "NO SIGNAL", "NO DATA", "INVALID SETUP"])
view = result if show == "All" else result[result["Signal"] == show]
st.dataframe(
    view[["Stock", "Symbol", "Signal", "Nifty Direction", "Freshness", "Signal Candle Time (IST)", "Detected At (IST)", "Signal Age (min)", "LTP", "Entry", "SL", "Risk/Share", "Quantity (₹2k risk)", "Planned Risk (₹)", "Target (1:2)", "Reason"]],
    use_container_width=True,
    hide_index=True,
)

with st.expander("Signal rules"):
    st.markdown(
        """
        **Nifty direction filter**\n        - Nifty 5-minute close above EMA 20 and EMA 20 above EMA 50 = BULLISH; only BUY setups are allowed.\n        - Nifty 5-minute close below EMA 20 and EMA 20 below EMA 50 = BEARISH; only SELL setups are allowed.\n        - Otherwise direction is SIDEWAYS; both sides are filtered out. If index data is unavailable, no trade direction is approved.\n\n        **BUY — Bullish Engulfing (5-minute)**
        - Previous closed 5-minute candle is bearish; latest closed 5-minute candle is bullish.
        - Latest candle's real body engulfs the previous candle's real body.
        - Entry = latest (second) candle close.
        - Stop-loss = the lower of the two candle lows.
        - Target = Entry + 2 × (Entry − SL).

        **SELL — Bearish Engulfing (5-minute)**
        - Previous closed 5-minute candle is bullish; latest closed 5-minute candle is bearish.
        - Latest candle's real body engulfs the previous candle's real body.
        - Entry = latest (second) candle close.
        - Stop-loss = the higher of the two candle highs.
        - Target = Entry − 2 × (SL − Entry).
        """
    )

st.warning(
    "This scanner uses Yahoo Finance 5-minute intraday candles, which may be delayed, revised or unavailable and are not an exchange-grade real-time feed. "
    "Signals appear only after a 5-minute candle closes; auto-refresh checks for new data but cannot make the data feed real-time. Verify prices with your broker before acting. "
    "The 1:2 target is a calculated level, not a guaranteed outcome. This is a technical screening tool, not investment advice."
)
st.caption("Position size is for cash-equity shares: floor(₹2,000 ÷ absolute Entry–SL distance). Planned risk is rounded down to stay within ₹2,000, before brokerage, taxes, slippage or gap risk. Derivatives require lot-size-aware sizing.")
