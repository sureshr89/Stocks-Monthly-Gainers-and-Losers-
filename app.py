from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(
    page_title="Nifty 50 Engulfing Scanner",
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


def completed_daily_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep completed daily candles; avoid using today's unfinished candle."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.copy()
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        frame.index = frame.index.tz_convert(IST).tz_localize(None)
    frame.index = pd.to_datetime(frame.index).normalize()
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    frame = frame[required].apply(pd.to_numeric, errors="coerce").dropna()
    now = datetime.now(IST)
    if now.time() < time(15, 35) and len(frame) and frame.index[-1].date() == now.date():
        frame = frame.iloc[:-1]
    return frame.sort_index()


@st.cache_data(ttl=300, show_spinner=False)
def load_history(symbol: str) -> pd.DataFrame:
    ticker = yf.Ticker(f"{symbol}.NS")
    raw = ticker.history(period="3mo", interval="1d", auto_adjust=False)
    return completed_daily_candles(raw)


def scan_stock(name: str, symbol: str) -> dict:
    try:
        candles = load_history(symbol)
        if len(candles) < 2:
            return {
                "Stock": name, "Symbol": symbol, "Signal": "NO DATA",
                "Candle Date": "—", "Entry": None, "SL": None,
                "Target (1:2)": None, "LTP": None,
                "Reason": "Not enough completed daily candles",
            }

        first = candles.iloc[-2]
        second = candles.iloc[-1]
        first_date = candles.index[-2].date()
        second_date = candles.index[-1].date()

        o1, h1, l1, c1 = map(float, (first["Open"], first["High"], first["Low"], first["Close"]))
        o2, h2, l2, c2 = map(float, (second["Open"], second["High"], second["Low"], second["Close"]))

        # Real-body engulfing: second candle body fully covers first candle body.
        bullish = c1 < o1 and c2 > o2 and o2 <= c1 and c2 >= o1
        bearish = c1 > o1 and c2 < o2 and o2 >= c1 and c2 <= o1

        signal = "NO SIGNAL"
        entry = sl = target = None
        reason = "Latest two completed candles do not form an engulfing pattern"

        if bullish:
            signal = "BUY"
            entry = c2
            sl = min(l1, l2)
            risk = entry - sl
            if risk > 0:
                target = entry + (2 * risk)
                reason = "Bullish engulfing: bullish body engulfs previous bearish body"
            else:
                signal = "INVALID SETUP"
                entry = sl = target = None
                reason = "Entry is not above the two-candle low"
        elif bearish:
            signal = "SELL"
            entry = c2
            sl = max(h1, h2)
            risk = sl - entry
            if risk > 0:
                target = entry - (2 * risk)
                reason = "Bearish engulfing: bearish body engulfs previous bullish body"
            else:
                signal = "INVALID SETUP"
                entry = sl = target = None
                reason = "Entry is not below the two-candle high"

        return {
            "Stock": name,
            "Symbol": symbol,
            "Signal": signal,
            "Candle Date": second_date.isoformat(),
            "Entry": round(entry, 2) if entry is not None else None,
            "SL": round(sl, 2) if sl is not None else None,
            "Target (1:2)": round(target, 2) if target is not None else None,
            "LTP": round(c2, 2),
            "Reason": reason,
        }
    except Exception as exc:
        return {
            "Stock": name, "Symbol": symbol, "Signal": "NO DATA",
            "Candle Date": "—", "Entry": None, "SL": None,
            "Target (1:2)": None, "LTP": None,
            "Reason": f"Yahoo Finance data unavailable ({type(exc).__name__})",
        }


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

st.title("📈 Nifty 50 Bullish / Bearish Engulfing Scanner")
st.caption("Daily-candle scanner · Entry, two-candle stop-loss and 1:2 target")

with st.sidebar:
    st.header("Scanner controls")
    st.caption("Data: Yahoo Finance · NSE symbols")
    refresh_seconds = st.selectbox("Auto-refresh", [60, 180, 300, 600], index=2,
                                   format_func=lambda x: f"Every {x // 60} minute(s)" if x >= 60 else f"Every {x} seconds")
    if st.button("🔄 Refresh now", use_container_width=True):
        load_history.clear()
        st.rerun()
    st.caption("Only completed daily candles are evaluated.")

st_autorefresh(interval=refresh_seconds * 1000, key="nifty50_engulfing_refresh")
now = datetime.now(IST)
st.write(f"**Scanner time (IST):** {now.strftime('%d %b %Y, %I:%M:%S %p')}")

rows = []
progress = st.progress(0, text="Scanning Nifty 50 stocks…")
for i, (name, symbol) in enumerate(STOCKS, start=1):
    rows.append(scan_stock(name, symbol))
    progress.progress(i / len(STOCKS), text=f"Scanned {i} of {len(STOCKS)} stocks")
progress.empty()

result = pd.DataFrame(rows)
buys = result[result["Signal"] == "BUY"]
sells = result[result["Signal"] == "SELL"]
no_data = result[result["Signal"] == "NO DATA"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Nifty 50 stocks", len(STOCKS))
m2.metric("BUY signals", len(buys))
m3.metric("SELL signals", len(sells))
m4.metric("No data", len(no_data))

if not buys.empty or not sells.empty:
    st.subheader("🔔 Live pattern alerts")
    alert_cols = st.columns(2)
    with alert_cols[0]:
        if buys.empty:
            st.info("No BUY signal")
        else:
            for _, row in buys.iterrows():
                st.markdown(f'<div class="signal-buy">🟢 BUY · {row["Stock"]}</div>', unsafe_allow_html=True)
                st.caption(f'Entry ₹{row["Entry"]:.2f}  |  SL ₹{row["SL"]:.2f}  |  Target ₹{row["Target (1:2)"]:.2f}')
    with alert_cols[1]:
        if sells.empty:
            st.info("No SELL signal")
        else:
            for _, row in sells.iterrows():
                st.markdown(f'<div class="signal-sell">🔴 SELL · {row["Stock"]}</div>', unsafe_allow_html=True)
                st.caption(f'Entry ₹{row["Entry"]:.2f}  |  SL ₹{row["SL"]:.2f}  |  Target ₹{row["Target (1:2)"]:.2f}')
else:
    st.info("No bullish or bearish engulfing signals on the latest completed daily candles.")

st.subheader("All Nifty 50 stocks")
show = st.selectbox("Show stocks", ["All", "BUY", "SELL", "NO SIGNAL", "NO DATA", "INVALID SETUP"])
view = result if show == "All" else result[result["Signal"] == show]
st.dataframe(
    view[["Stock", "Symbol", "Signal", "Candle Date", "LTP", "Entry", "SL", "Target (1:2)", "Reason"]],
    use_container_width=True,
    hide_index=True,
)

with st.expander("Signal rules"):
    st.markdown(
        """
        **BUY — Bullish Engulfing**
        - Previous candle is bearish; latest completed candle is bullish.
        - Latest candle's real body engulfs the previous candle's real body.
        - Entry = latest (second) candle close.
        - Stop-loss = the lower of the two candle lows.
        - Target = Entry + 2 × (Entry − SL).

        **SELL — Bearish Engulfing**
        - Previous candle is bullish; latest completed candle is bearish.
        - Latest candle's real body engulfs the previous candle's real body.
        - Entry = latest (second) candle close.
        - Stop-loss = the higher of the two candle highs.
        - Target = Entry − 2 × (SL − Entry).
        """
    )

st.warning(
    "This scanner uses daily candles from Yahoo Finance, which may be delayed, incomplete or unavailable. "
    "Signals are evaluated only after a completed daily candle; verify prices with your broker before acting. "
    "The 1:2 target is a calculated level, not a guaranteed outcome. This is a technical screening tool, not investment advice."
)
st.caption("Nifty 50 constituent snapshot used in this version: 28 Oct 2026. Index membership can change at NSE reviews.")
