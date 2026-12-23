from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India — Index BTST", page_icon="📊", layout="wide")

# Yahoo Finance symbols. A missing symbol/data feed is shown as unavailable,
# never replaced with fabricated prices.
INDEXES = [
    {"name": "Nifty 50", "ticker": "^NSEI", "exchange": "NSE", "expiry": "weekly_tuesday", "expiry_label": "Weekly Tuesday"},
    {"name": "Bank Nifty", "ticker": "^NSEBANK", "exchange": "NSE", "expiry": "monthly_tuesday", "expiry_label": "Monthly Tuesday"},
    {"name": "Sensex", "ticker": "^BSESN", "exchange": "BSE", "expiry": "weekly_thursday", "expiry_label": "Weekly Thursday"},
    {"name": "Fin Nifty", "ticker": "^CNXFIN", "exchange": "NSE", "expiry": "monthly_tuesday", "expiry_label": "Monthly Tuesday"},
    {"name": "Nifty Midcap Select", "ticker": "^NSEMDCP50", "exchange": "NSE", "expiry": "monthly_tuesday", "expiry_label": "Monthly Tuesday"},
    {"name": "Bankex", "ticker": "^BANKEX", "exchange": "BSE", "expiry": "monthly_thursday", "expiry_label": "Monthly Thursday"},
]


def next_weekday(day: date, weekday: int) -> date:
    delta = (weekday - day.weekday()) % 7
    return day + timedelta(days=delta or 7)


def last_weekday_of_month(day: date, weekday: int) -> date:
    if day.month == 12:
        first_next = date(day.year + 1, 1, 1)
    else:
        first_next = date(day.year, day.month + 1, 1)
    last = first_next - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def expiry_for(index: dict, today: date) -> date:
    rule = index["expiry"]
    if rule == "weekly_tuesday":
        return next_weekday(today, 1)
    if rule == "weekly_thursday":
        return next_weekday(today, 3)
    weekday = 1 if rule == "monthly_tuesday" else 3
    candidate = last_weekday_of_month(today, weekday)
    if candidate < today:
        if today.month == 12:
            nxt = date(today.year + 1, 1, 1)
        else:
            nxt = date(today.year, today.month + 1, 1)
        candidate = last_weekday_of_month(nxt, weekday)
    return candidate


@st.cache_data(ttl=300, show_spinner=False)
def get_history(ticker: str) -> pd.DataFrame:
    frame = yf.Ticker(ticker).history(period="3mo", interval="1d", auto_adjust=False)
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.copy()
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
    frame.index = pd.to_datetime(frame.index).normalize()
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    return frame[required].apply(pd.to_numeric, errors="coerce").dropna().sort_index()


def analyse(index: dict, frame: pd.DataFrame, today: date) -> dict:
    if frame.empty or len(frame) < 3:
        return {"Index": index["name"], "Data": "Unavailable", "Signal": "NO DATA"}
    latest_day = frame.index[-1].date()
    candle = frame.iloc[-1]
    previous = frame.iloc[-2]
    week_start = latest_day - timedelta(days=latest_day.weekday())
    week = frame.loc[frame.index.date >= week_start]
    if week.empty:
        return {"Index": index["name"], "Data": "Unavailable", "Signal": "NO DATA"}

    weekly_open = float(week.iloc[0]["Open"])
    weekly_high = float(week["High"].max())
    weekly_low = float(week["Low"].min())
    close = float(candle["Close"])
    opn = float(candle["Open"])
    prev_high = float(previous["High"])
    prev_low = float(previous["Low"])
    weekly_change = (close / weekly_open - 1) * 100 if weekly_open else 0.0

    expiry = expiry_for(index, today)
    pre_expiry_session = expiry - timedelta(days=1)
    is_pre_expiry = today == pre_expiry_session and latest_day == today

    if not is_pre_expiry:
        signal = "WAIT"
        reason = "Signal only evaluated on the session before scheduled expiry"
    elif close > weekly_open and close > prev_high and close > opn:
        signal = "CALL SETUP"
        reason = "Weekly strength + close above previous session high"
    elif close < weekly_open and close < prev_low and close < opn:
        signal = "PUT SETUP"
        reason = "Weekly weakness + close below previous session low"
    else:
        signal = "NO TRADE"
        reason = "No confirmed end-of-day breakout in the weekly direction"

    return {
        "Index": index["name"],
        "Exchange": index["exchange"],
        "Expiry Cycle": index["expiry_label"],
        "Next Expiry*": expiry.isoformat(),
        "Latest Candle": latest_day.isoformat(),
        "LTP / Close": round(close, 2),
        "Weekly Open": round(weekly_open, 2),
        "Week High": round(weekly_high, 2),
        "Week Low": round(weekly_low, 2),
        "Week Change %": round(weekly_change, 2),
        "Previous High": round(prev_high, 2),
        "Previous Low": round(prev_low, 2),
        "Signal": signal,
        "Reason": reason,
        "Data": "Yahoo daily candle",
    }


st.title("📊 TradeMind India")
st.subheader("Multi-index weekly options BTST scanner")
st.caption("Analyses Nifty, Bank Nifty, Sensex and other index underlyings independently.")

with st.sidebar:
    st.header("Controls")
    st.caption("Yahoo Finance daily candle data · cached for 5 minutes")
    if st.button("Refresh market data", use_container_width=True):
        get_history.clear()
        st.rerun()

today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
st.write(f"**Analysis date:** {today.strftime('%d %b %Y')}")
st.info("BTST means entering near the close before the contract expiry and carrying overnight. The scanner waits for a confirmed weekly-direction breakout; it does not force a trade.")

rows = []
with st.spinner("Loading index candles and analysing the trading week…"):
    for item in INDEXES:
        try:
            rows.append(analyse(item, get_history(item["ticker"]), today))
        except Exception as exc:
            rows.append({
                "Index": item["name"],
                "Exchange": item["exchange"],
                "Expiry Cycle": item["expiry_label"],
                "Signal": "NO DATA",
                "Reason": f"Yahoo feed unavailable ({type(exc).__name__})",
                "Data": "Unavailable",
            })

result = pd.DataFrame(rows)
if not result.empty:
    def signal_style(value: str) -> str:
        if value == "CALL SETUP":
            return "background-color: #d9f2e3; color: #075c2b; font-weight: bold"
        if value == "PUT SETUP":
            return "background-color: #f8dddd; color: #8b1717; font-weight: bold"
        return "color: #777777"

    st.dataframe(
        result.style.map(signal_style, subset=["Signal"]),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("How the BTST signal works")
st.markdown(
    """
- **CALL SETUP:** On the session before expiry, the index must close above the week's opening price, above the previous session's high, and above its own open.
- **PUT SETUP:** On the session before expiry, the index must close below the week's opening price, below the previous session's low, and below its own open.
- **NO TRADE / WAIT:** If the conditions are not met, no overnight direction is suggested.
"""
)

st.warning(
    "Important data limitation: this version uses Yahoo Finance daily index candles only. "
    "It does not read live NSE/BSE option chains, strike-wise OI, PCR, IV, bid/ask or option premiums. "
    "Therefore it shows an underlying-index direction setup only; it does not generate an option strike, entry premium, stop-loss or target. "
    "Yahoo data may be delayed or incomplete."
)
st.caption(
    "*Expiry dates are calculated from the regular weekday cycle. Exchange holidays can move expiry to an earlier session. "
    "Confirm the exact listed contract expiry with NSE/BSE or your broker before trading. "
    "Weekly index options are available for Nifty 50 on NSE and Sensex on BSE; Bank Nifty, Fin Nifty, Midcap Select and Bankex are monthly contracts."
)
