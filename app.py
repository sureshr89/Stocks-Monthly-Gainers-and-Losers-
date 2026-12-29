from __future__ import annotations

from datetime import datetime, time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import json

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from streamlit_autorefresh import st_autorefresh
from dhan_data import get_dhan_client, get_dhan_history, get_mcx_front_contracts, get_mcx_history, get_index_history, get_all_index_quotes

from scanner_logic import (detect_reversal_setup, confirm_immediate_breakout, parse_constituents_csv, valid_stop_for_direction, confirm_breakout_volume, confirm_either_volume, validate_ohlcv, has_consecutive_bars, validate_ohlc, market_direction_allows_signal, aggregate_completed_15m_candles)

st.set_page_config(
    page_title="Indices + NSE + MCX Trading Signals",
    page_icon="📈",
    layout="wide",
)

# Official NSE Indices Nifty 50 constituent CSV; cached for 24 hours.
NIFTY50_CONSTITUENTS_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_nifty50_constituents() -> list[tuple[str, str]]:
    response = requests.get(
        NIFTY50_CONSTITUENTS_URL,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"},
        timeout=20,
    )
    response.raise_for_status()
    pairs = parse_constituents_csv(response.content.decode("utf-8-sig"))
    if len(pairs) != 50 or len({symbol for _, symbol in pairs}) != 50:
        raise ValueError("NSE file must contain exactly 50 unique Nifty 50 symbols")
    return pairs


try:
    STOCKS = load_nifty50_constituents()
except Exception as exc:
    st.error(
        "Could not verify the Nifty 50 constituent list from NSE Indices. "
        f"Scanner stopped to avoid scanning a stale or partial stock universe ({type(exc).__name__})."
    )
    st.stop()

IST = ZoneInfo("Asia/Kolkata")


def completed_intraday_candles(frame: pd.DataFrame, minutes: int = 5) -> pd.DataFrame:
    """Return only fully closed Dhan intraday candles, with timestamps in IST."""
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize(IST)
    else:
        frame.index = frame.index.tz_convert(IST)
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    if "Volume" not in frame.columns:
        frame["Volume"] = float("nan")
    frame = frame[required + ["Volume"]].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=required).sort_index()
    if not validate_ohlcv(frame):
        return pd.DataFrame()
    now = pd.Timestamp.now(tz=IST)
    return frame[(frame.index + pd.Timedelta(minutes=minutes)) <= now]


def candle_ohlc_text(row: pd.Series) -> str:
    """Compact, consistent OHLC snapshot for signal diagnostics."""
    return "O={:.2f} H={:.2f} L={:.2f} C={:.2f}".format(
        *(float(row[key]) for key in ("Open", "High", "Low", "Close"))
    )


@st.cache_data(ttl=60, show_spinner=False)
def load_history(symbol: str, interval: str = "5") -> pd.DataFrame:
    minutes = int(interval)
    return completed_intraday_candles(get_dhan_history(symbol, days=5, interval=interval), minutes=minutes)



INDEX_NAMES = ["NIFTY 50", "BANK NIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY"]

@st.cache_data(ttl=60, show_spinner=False)
def load_index_history(index_name: str, interval: str = "5") -> pd.DataFrame:
    minutes = int(interval)
    # Pass interval positionally to remain compatible with cached/older helper signatures.
    frame = get_index_history(index_name, interval)
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    frame = frame[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce").dropna()
    if not validate_ohlc(frame):
        return pd.DataFrame()
    return frame[(frame.index + pd.Timedelta(minutes=minutes)) <= pd.Timestamp.now(tz=IST)]


def scan_index(index_name: str, market_direction: str = "UNAVAILABLE") -> dict:
    now = datetime.now(IST)
    result = {"Index": index_name, "Market Direction": market_direction, "Signal": "NO SIGNAL", "Pattern": "—", "Entry": None, "Stop Loss": None, "Target": None, "Signal Age (min)": None, "Latest Completed Candle (IST)": None, "Pattern Candle (IST)": None, "Pattern OHLC": None, "Confirmation Candle (IST)": None, "Confirmation OHLC": None, "Reason": "No qualified reversal and immediate 1-minute confirmation"}
    if not (time(9, 15) <= now.time().replace(tzinfo=None) < time(15, 30)):
        result.update({"Signal": "OUTSIDE SESSION", "Reason": "Index scanner window is 09:15–15:30 IST"})
        return result
    try:
        candles = load_index_history(index_name, interval="5")
        one_min = load_index_history(index_name, interval="1")
        if candles is None or candles.empty:
            result.update({"Signal": "NO DATA", "Reason": "Dhan returned no valid completed 5-minute index candles"})
            return result
        today = now.date()
        today_candles = candles[[ts.date() == today for ts in candles.index]]
        today_one = one_min[[ts.date() == today for ts in one_min.index]] if one_min is not None and not one_min.empty else pd.DataFrame()
        if today_candles.empty or today_candles.index[0].time().replace(tzinfo=None) != time(9, 15):
            result.update({"Signal": "FILTERED", "Reason": "09:15 index opening candle unavailable; daily-open alignment cannot be verified"})
            return result
        if len(today_candles) < 5:
            result.update({"Signal": "NO DATA", "Reason": "At least five completed 5-minute candles are required"})
            return result
        recent = today_candles.iloc[-5:]
        if not has_consecutive_bars(recent.index, 5):
            result.update({"Signal": "FILTERED", "Reason": "A 5-minute candle is missing in the reversal-pattern sequence"})
            return result
        pattern_bar = today_candles.iloc[-1]
        pattern_time = today_candles.index[-1]
        confirmation_start = pattern_time + pd.Timedelta("5min")
        confirmation_end = confirmation_start + pd.Timedelta("1min")
        result["Pattern Candle (IST)"] = pattern_time.strftime("%d %b %Y %H:%M")
        result["Pattern OHLC"] = candle_ohlc_text(pattern_bar)
        result["Latest Completed Candle (IST)"] = (today_candles.index[-1] + pd.Timedelta("5min")).strftime("%d %b %Y %H:%M")
        if confirmation_start not in today_one.index:
            result.update({"Signal": "NO SIGNAL", "Reason": "Waiting for the immediate next completed 1-minute confirmation candle"})
            return result
        confirmation = today_one.loc[confirmation_start]
        if isinstance(confirmation, pd.DataFrame):
            result.update({"Signal": "FILTERED", "Reason": "Duplicate 1-minute confirmation timestamp"})
            return result
        result["Confirmation Candle (IST)"] = confirmation_start.strftime("%d %b %Y %H:%M")
        result["Confirmation OHLC"] = candle_ohlc_text(confirmation)
        result["Signal Age (min)"] = round(max(0.0, (pd.Timestamp.now(tz=IST) - confirmation_end).total_seconds() / 60), 1)
        p3, p2, p1 = [today_candles.iloc[i] for i in (-4, -3, -2)]
        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            return result
        pattern, direction, stop, _ = setup
        result["Pattern"] = pattern
        close = float(confirmation["Close"])
        if not confirm_immediate_breakout(direction, close, float(pattern_bar["Close"])):
            result.update({"Signal": "FILTERED", "Reason": "Immediate next 1-minute candle did not close strictly above/below the 5-minute reversal candle close"})
            return result
        required_market_direction = "BULLISH" if direction == "BUY" else "BEARISH"
        if market_direction != required_market_direction:
            result.update({"Signal": "FILTERED", "Reason": f"{direction} setup blocked: {index_name} direction is {market_direction}; {required_market_direction} alignment is required"})
            return result
        index_open = float(today_candles["Open"].iloc[0])
        result["Today Open"] = index_open
        result["LTP"] = float(today_one["Close"].iloc[-1]) if not today_one.empty else float(confirmation["Close"])
        if (direction == "BUY" and close <= index_open) or (direction == "SELL" and close >= index_open):
            result.update({"Signal": "FILTERED", "Reason": f"{direction} blocked: 1-minute confirmation close is on the wrong side of this index's 09:15 open"})
            return result
        if not valid_stop_for_direction(direction, close, stop):
            result.update({"Signal": "INVALID SETUP", "Reason": "Pattern stop-loss is on the wrong side of index entry"})
            return result
        risk = abs(close - float(stop))
        if not pd.notna(risk) or risk <= 0:
            result.update({"Signal": "INVALID SETUP", "Reason": "Index entry and stop-loss are equal or invalid"})
            return result
        target = close + 2 * risk if direction == "BUY" else close - 2 * risk
        result.update({"Signal": direction, "Entry": close, "Stop Loss": float(stop), "Target": target, "Reason": "Qualified index spot setup; immediate 1-minute confirmation; volume filter not applied to spot indices"})
        return result
    except Exception as exc:
        result.update({"Signal": "NO DATA", "Reason": f"Dhan index history unavailable: {type(exc).__name__}: {str(exc)[:160]}"})
        return result

def _session_date(index_value) -> object:
    ts = pd.Timestamp(index_value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST)
    return ts.date()


def scan_stock(name: str, symbol: str, nifty_direction: str = "UNAVAILABLE") -> dict:
    detected_at = datetime.now(IST)
    base = {
        "Stock": name, "Symbol": symbol, "Signal Name": "—", "Signal": "NO SIGNAL",
        "Signal Time (IST)": "—", "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
        "Signal Age (min)": None, "Entry": None, "Stop Loss": None, "Exit / Target (1:2)": None,
        "Position Size (shares)": 0, "Planned Risk (₹)": 0.0, "Volume vs avg prior 5x": None, "LTP": None, "Today Open": None,
        "Reason": "No reversal pattern followed by immediate 1-minute confirmation",
        "Pattern Candle (IST)": None, "Pattern OHLC": None, "Confirmation Candle (IST)": None, "Confirmation OHLC": None,
        "Pattern Volume OK": None, "Breakout Volume OK": None, "Pattern Volume vs prior 5x": None,
    }
    if not (time(9, 0) <= detected_at.time().replace(tzinfo=None) < time(16, 0)):
        base["Signal"] = "OUTSIDE SESSION"
        base["Reason"] = "NSE scanner window is 09:00–16:00 IST"
        return base
    try:
        five_min = load_history(symbol, interval="5")
        one_min = load_history(symbol, interval="1")
        if len(five_min) < 6:
            base.update({"Signal": "NO DATA", "Reason": "Need six completed 5-minute candles for pattern context and reversal-volume baseline"})
            return base
        today = detected_at.date()
        today_5m = five_min[[ts.date() == today for ts in five_min.index]].copy()
        today_1m = one_min[[ts.date() == today for ts in one_min.index]].copy() if one_min is not None and not one_min.empty else pd.DataFrame()
        if not today_5m.empty and today_5m.index[0].time().replace(tzinfo=None) == time(9, 15):
            base["Today Open"] = float(today_5m["Open"].iloc[0])
        if today_5m.empty or today_5m.index[0].time().replace(tzinfo=None) != time(9, 15):
            base.update({"Signal": "FILTERED", "Reason": "The 09:15 NSE opening candle is missing"})
            return base
        if len(today_5m) < 6:
            base.update({"Signal": "NO DATA", "Reason": "Need five 5-minute context candles plus the completed reversal candle"})
            return base
        recent = today_5m.iloc[-6:]
        if not has_consecutive_bars(recent.index, 5):
            base.update({"Signal": "FILTERED", "Reason": "A 5-minute candle is missing inside the reversal-pattern sequence"})
            return base
        pattern_bar = today_5m.iloc[-1]
        pattern_time = today_5m.index[-1]
        p3, p2, p1 = [today_5m.iloc[i] for i in (-4, -3, -2)]
        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            if not today_1m.empty:
                base["LTP"] = round(float(today_1m["Close"].iloc[-1]), 2)
            return base
        pattern, direction, stop, reason = setup
        base["Signal Name"] = pattern
        base["Pattern Candle (IST)"] = pattern_time.strftime("%d %b %Y %H:%M")
        base["Pattern OHLC"] = candle_ohlc_text(pattern_bar)
        base["Pattern Volume OK"] = None
        pattern_prior = pd.to_numeric(today_5m["Volume"].iloc[-6:-1], errors="coerce")
        pattern_ok, pattern_ratio = confirm_breakout_volume(pattern_prior, pattern_bar.get("Volume"))
        base["Pattern Volume OK"] = pattern_ok
        base["Pattern Volume vs prior 5x"] = round(pattern_ratio, 2) if pattern_ratio is not None else None
        if not market_direction_allows_signal(direction, nifty_direction):
            base.update({"Signal": "FILTERED", "Reason": f"{direction} blocked: NIFTY 50 direction is {nifty_direction}; matching index direction is required"})
            return base

        confirmation_start = pattern_time + pd.Timedelta("5min")
        confirmation_end = confirmation_start + pd.Timedelta("1min")
        if confirmation_start not in today_1m.index:
            base.update({"Signal": "NO SIGNAL", "Reason": "Waiting for the immediate next completed 1-minute confirmation candle"})
            return base
        confirmation = today_1m.loc[confirmation_start]
        if isinstance(confirmation, pd.DataFrame):
            base.update({"Signal": "FILTERED", "Reason": "Duplicate 1-minute confirmation timestamp"})
            return base
        base["Confirmation Candle (IST)"] = confirmation_start.strftime("%d %b %Y %H:%M")
        base["Confirmation OHLC"] = candle_ohlc_text(confirmation)
        base["Signal Time (IST)"] = confirmation_end.strftime("%d %b %Y %H:%M:%S")
        base["Signal Age (min)"] = round(max(0.0, (pd.Timestamp.now(tz=IST) - confirmation_end).total_seconds() / 60), 1)
        breakout_close = float(confirmation["Close"])
        base["LTP"] = round(float(today_1m["Close"].iloc[-1]), 2)
        if not confirm_immediate_breakout(direction, breakout_close, float(pattern_bar["Close"])):
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} rejected: immediate next 1-minute candle did not close strictly {'above' if direction == 'BUY' else 'below'} the 5-minute reversal close"})
            return base
        stock_open = float(today_5m["Open"].iloc[0])
        if (direction == "BUY" and breakout_close <= stock_open) or (direction == "SELL" and breakout_close >= stock_open):
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} rejected: 1-minute confirmation close is on the wrong side of today's open"})
            return base

        # Confirmation volume is tested against exactly the five completed 1m
        # candles immediately preceding the 1m confirmation bar.
        pos = today_1m.index.get_loc(confirmation_start)
        if isinstance(pos, slice) or pos < 5:
            base.update({"Signal": "FILTERED", "Reason": "Five preceding completed 1-minute candles are unavailable for confirmation-volume validation"})
            return base
        volume_window = today_1m.index[pos - 5:pos + 1]
        if not has_consecutive_bars(volume_window, 1):
            base.update({"Signal": "FILTERED", "Reason": "The immediate 1-minute confirmation and its five volume-baseline candles must be consecutive"})
            return base
        confirm_prior = pd.to_numeric(today_1m["Volume"].iloc[pos - 5:pos], errors="coerce")
        confirm_ok, confirm_ratio = confirm_breakout_volume(confirm_prior, confirmation.get("Volume"))
        base["Breakout Volume OK"] = confirm_ok
        ratios = [v for v in (pattern_ratio, confirm_ratio) if v is not None]
        base["Volume vs avg prior 5x"] = round(max(ratios), 2) if ratios else None
        if not confirm_either_volume(pattern_ok, confirm_ok):
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} rejected: neither 5-minute reversal nor immediate 1-minute confirmation volume exceeded 1.75x its own preceding-five-candle average"})
            return base
        if not valid_stop_for_direction(direction, breakout_close, stop):
            base.update({"Signal": "INVALID SETUP", "Reason": "Pattern stop-loss is not on the correct side of the 1-minute confirmation entry"})
            return base
        risk = abs(breakout_close - stop)
        if risk <= 0:
            base.update({"Signal": "INVALID SETUP", "Reason": "Entry and pattern stop-loss are at the same price"})
            return base
        qty = int(2000 // risk)
        if qty < 1:
            base.update({"Signal": "POSITION SIZE TOO SMALL", "Entry": round(breakout_close, 2), "Stop Loss": round(stop, 2), "Reason": "One share would exceed the ₹2,000 planned-risk limit"})
            return base
        target = breakout_close + 2 * risk if direction == "BUY" else breakout_close - 2 * risk
        base.update({
            "Signal": direction, "Entry": round(breakout_close, 2), "Stop Loss": round(stop, 2),
            "Exit / Target (1:2)": round(target, 2), "Position Size (shares)": qty,
            "Planned Risk (₹)": round(qty * risk, 2),
            "Reason": reason.replace("waiting for next-candle breakout", "confirmed by immediate 1-minute breakout"),
        })
        return base
    except Exception as exc:
        base.update({"Signal": "NO DATA", "Reason": f"Dhan intraday data unavailable: {type(exc).__name__}: {str(exc)[:180]}"})
        return base

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    .block-container { max-width: 1560px; padding: 1.05rem 1.45rem .8rem; }
    [data-testid="stVerticalBlock"] { gap: .52rem; }
    [data-testid="stHorizontalBlock"] { gap: .55rem; }
    [data-testid="stMetric"] { background: var(--secondary-background-color); border: 1px solid rgba(128,128,128,.16); border-radius: 9px; padding: 9px 11px; }
    [data-testid="stMetricLabel"] { font-size: .72rem; line-height: 1.1; }
    [data-testid="stMetricValue"] { font-size: 1.22rem; line-height: 1.2; }
    h1 { font-size: 1.8rem !important; line-height: 1.4 !important; letter-spacing: -.035em; padding: .22rem 0 .42rem !important; margin: .18rem 0 .12rem !important; overflow: visible !important; }
    .brand-title { display: block; min-height: 2.5rem; line-height: 1.4 !important; padding: .12rem 0 .28rem !important; overflow: visible !important; font-weight: 850; background: linear-gradient(90deg,#22c55e 0%,#38bdf8 48%,#f59e0b 100%); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; color: transparent; }
    h2 { font-size: 1.12rem !important; letter-spacing: -.02em; margin: .45rem 0 .1rem !important; }
    h3 { font-size: .96rem !important; }
    p, li, label, [data-testid="stCaptionContainer"] { font-size: .79rem; line-height: 1.42; }
    [data-testid="stAlert"] { padding: .55rem .75rem; }
    .signal-buy, .signal-sell { border-radius: 13px; padding: 16px 18px; font-size: 1rem; font-weight: 850; margin: 9px 0; box-shadow: 0 0 0 1px rgba(255,255,255,.04); }
    @keyframes buyPulse { 0%,100% { box-shadow: 0 0 0 1px rgba(34,197,94,.35), 0 0 8px rgba(34,197,94,.12); } 50% { box-shadow: 0 0 0 2px rgba(34,197,94,.9), 0 0 19px rgba(34,197,94,.55); } }
    @keyframes sellPulse { 0%,100% { box-shadow: 0 0 0 1px rgba(239,68,68,.35), 0 0 8px rgba(239,68,68,.12); } 50% { box-shadow: 0 0 0 2px rgba(239,68,68,.9), 0 0 19px rgba(239,68,68,.55); } }
    .signal-buy { animation: buyPulse 1.35s ease-in-out infinite; background: rgba(22,163,74,.17); border-width:2px; }
    .signal-sell { animation: sellPulse 1.35s ease-in-out infinite; background: rgba(220,38,38,.17); border-width:2px; }
    @media (prefers-reduced-motion: reduce) { .signal-buy, .signal-sell { animation: none; } }
    .signal-buy { border: 1px solid #239b6a; background: rgba(35,155,106,.09); color: var(--text-color); }
    .signal-sell { border: 1px solid #d65c5c; background: rgba(214,92,92,.09); color: var(--text-color); }
    .index-neutral { border: 1px solid rgba(128,128,128,.35); background: var(--secondary-background-color); color: var(--text-color); border-radius: 9px; padding: 9px 11px; font-size: .82rem; font-weight: 700; margin: 5px 0; }
    hr { margin: .4rem 0 !important; }
    @media (max-width: 640px) {
      .block-container { padding: .55rem .65rem .8rem; }
      h1 { font-size: 1.25rem !important; line-height: 1.4 !important; min-height: 1.9rem; }
      [data-testid="stMetric"] { padding: 7px 8px; }
      [data-testid="stMetricValue"] { font-size: 1rem; }
      .signal-buy, .signal-sell { padding: 8px; overflow-wrap: anywhere; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<h1 class="brand-title">MARKET PULSE <span style="color:#38bdf8">·</span> NSE + MCX</h1>', unsafe_allow_html=True)

trading_prayers = [
    "🙏🐘 O Lord Ganesha, bless my trading with clarity, patience and disciplined decisions. Help me identify quality setups, follow my entry and stop-loss rules, avoid greed and fear, and protect my capital. May my efforts lead to steady, honest success. 📈🙏",
    "🙏🐘 Lord Ganesha, guide me to wait for quality setups, respect my stop-loss, manage risk wisely and never trade from greed or fear. May discipline shape every decision. 📈✨",
    "🙏🐘 Ganpati Bappa, give me wisdom to read the market calmly, patience to avoid forced trades and courage to accept small losses. Protect my capital and guide me toward honest progress. 🙏📊",
    "🙏🐘 Lord Ganesha, remove impulsive decisions from my trading. Help me follow my plan, size positions responsibly and preserve my capital while working toward success with humility. 📈🙏",
    "🙏🐘 Ganpati Bappa, bless my efforts with clear judgement. Let me enter only when my setup is confirmed, exit by my rules and value discipline more than quick profits. 🙏✨",
    "🙏🐘 O Lord Ganesha, keep my mind steady through market ups and downs. Help me control risk, learn from every trade and build success patiently and honestly. 📈🪷",
]
wealth_prayers = [
    "🙏🪷 Maa Mahalakshmi, bless me with honest wealth, financial stability and lasting prosperity. Guide me to grow my money wisely, protect my savings and trading capital, avoid unnecessary losses, and use every gain with gratitude and responsibility. 💰✨",
    "🙏🪷 Goddess Lakshmi, may my earnings grow through honest effort and wise choices. Help me save consistently, protect what I have earned and build lasting financial security with gratitude. 💰🙏",
    "🙏🪷 Maa Lakshmi, bless my home with abundance and my work with prosperity. Guide me to manage money carefully, avoid waste and greed, and use wealth for good. 🌸💰",
    "🙏🪷 Divine Mother Lakshmi, help me build wealth patiently and ethically. May I protect my capital, make thoughtful financial decisions and create stability for my family and future. 💰✨",
    "🙏🪷 Maa Mahalakshmi, bless me with opportunities to earn through honest work. Give me wisdom to save, invest prudently, avoid unnecessary risks and share prosperity generously. 🌺💰",
    "🙏🪷 Goddess Lakshmi, may prosperity come with peace, wisdom and responsibility. Help me preserve my wealth, grow it steadily and remain humble and thankful. 🙏💰",
]
day_number = datetime.now(IST).timetuple().tm_yday
trading_prayer = trading_prayers[(day_number - 1) % len(trading_prayers)]
wealth_prayer = wealth_prayers[(day_number - 1) % len(wealth_prayers)]


st.markdown(
    f"""
    <style>
    .god-blessing-top {{
      margin: 8px 0 12px; padding: 11px 12px;
      text-align: center; border: 1px solid rgba(242,198,109,.5);
      border-radius: 10px; background: rgba(242,198,109,.08);
      color: var(--text-color); font-size: 14px; font-weight: 750;
      line-height: 1.45;
    }}
    </style>
    <div class="god-blessing-top">{trading_prayer}</div>
    """,
    unsafe_allow_html=True,
)
st.caption("Dhan market data · Index, NSE stock and MCX 5-minute signals")

st_autorefresh(interval=60_000, key="nifty50_reversal_refresh")
now = datetime.now(IST)
st.caption(f"Updated {now.strftime('%I:%M:%S %p')} IST")

try:
    get_dhan_client()
except Exception as exc:
    st.error(f"Dhan connection is not ready: {exc}")
    st.info("Add DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN to Streamlit Secrets, then restart the app. Never share the token in chat or commit it to GitHub.")
    st.stop()

nse_session_active = time(9, 0) <= now.time().replace(tzinfo=None) < time(16, 0)
mcx_session_active = time(9, 0) <= now.time().replace(tzinfo=None) < time(21, 30)

@st.cache_data(ttl=60, show_spinner=False)
def load_all_index_quotes():
    return get_all_index_quotes()


st.subheader("INDEX PRICE DIRECTION · LIVE FILTER")
st.caption("One batched Dhan quote · BULLISH when LTP is above today's open · BEARISH when below today's open")
if time(9, 15) <= now.time().replace(tzinfo=None) < time(15, 30):
    try:
        index_quotes = load_all_index_quotes()
    except Exception as exc:
        index_quotes = {name: {"direction": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {str(exc)[:120]}"} for name in INDEX_NAMES}

    # Responsive cards: five across on wide screens, two across on phones.
    direction_cards = [
        '<style>'
        '.index-direction-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.65rem;align-items:stretch}'
        '.index-direction-card{min-width:0;min-height:112px;padding:.8rem;border-radius:14px;overflow-wrap:anywhere}'
        '.index-direction-name{font-size:.78rem;font-weight:800}'
        '.index-direction-value{font-size:.9rem;margin:4px 0;font-weight:700}'
        '.index-direction-details{font-size:.68rem;line-height:1.45;font-weight:500}'
        '@media(max-width:768px){.index-direction-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem}.index-direction-card{min-height:104px;padding:.65rem}.index-direction-details{font-size:.64rem}}'
        '</style><div class="index-direction-grid">'
    ]
    for index_name in INDEX_NAMES:
        quote = index_quotes.get(index_name, {"direction": "UNAVAILABLE"})
        direction = quote.get("direction", "UNAVAILABLE")
        card_class = "signal-buy" if direction == "BULLISH" else "signal-sell" if direction == "BEARISH" else "index-neutral"
        if direction in ("BULLISH", "BEARISH"):
            details = (
                f'LTP {quote["ltp"]:,.2f}<br>'
                f'Open {quote["open"]:,.2f}<br>'
                f'vs open {quote["open_change_pct"]:+.2f}%'
            )
        else:
            details = quote.get("reason", "Direction unavailable")
        direction_cards.append(
            f'<div class="{card_class} index-direction-card">'
            f'<div class="index-direction-name">{index_name}</div>'
            f'<div class="index-direction-value">{direction}</div>'
            f'<div class="index-direction-details">{details}</div></div>'
        )
    direction_cards.append('</div>')
    st.markdown("".join(direction_cards), unsafe_allow_html=True)
else:
    index_quotes = {name: {"direction": "OUTSIDE SESSION", "reason": "Index quote filter operates 09:15–15:30 IST"} for name in INDEX_NAMES}
    st.info("Index direction filter is outside its 09:15–15:30 IST operating window.")

# Index spot signals are directional references for manual options decisions;
# entry/SL/target are index points, not option-premium prices.
st.subheader("📊 INDICES · OPTIONS UNDERLYINGS")
st.caption("NIFTY 50 · BANK NIFTY · SENSEX · FINNIFTY · MIDCPNIFTY")
st.caption("5-minute reversal patterns + immediate next 1-minute confirmation · own LTP vs today's open direction filter · no volume filter (spot index volume unavailable) · 1:2 target · latest 6 signals")
index_rows = [scan_index(name, index_quotes.get(name, {}).get("direction", "UNAVAILABLE")) for name in INDEX_NAMES]
if "retained_index_signals" not in st.session_state:
    st.session_state.retained_index_signals = {}
for candidate in index_rows:
    quote = index_quotes.get(candidate["Index"], {})
    candidate["Today Open"] = quote.get("open", candidate.get("Today Open"))
    candidate["LTP"] = quote.get("ltp", candidate.get("LTP"))
    old = st.session_state.retained_index_signals.get(candidate["Index"])
    if old:
        old.update({"Today Open": candidate["Today Open"], "LTP": candidate["LTP"]})
    if candidate["Signal"] in ("BUY", "SELL"):
        st.session_state.retained_index_signals[candidate["Index"]] = candidate
index_signals = sorted(st.session_state.retained_index_signals.values(), key=lambda item: pd.to_datetime(item.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)
if index_signals:
    st.caption(f"Showing {min(len(index_signals), 6)} latest confirmed index signals")
    for rank, signal in enumerate(index_signals[:6], start=1):
        is_buy = signal["Signal"] == "BUY"
        css_class = "signal-buy" if is_buy else "signal-sell"
        op, px = signal.get("Today Open"), signal.get("LTP")
        move = (px - op) if op is not None and px is not None else None
        move_line = f'Today open: {move:+,.2f} pts ({move / op * 100:+.2f}%)' if move is not None and op else 'Today open movement unavailable'
        st.markdown(
            f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Index"]} SPOT</b><b>{signal["Signal"]}</b></div>'
            f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Pattern"]} · 5m · {signal["Signal Age (min)"]:.1f} min old</div>'
            f'<div style="font-size:11px;font-weight:700">{move_line}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY {signal["Entry"]:,.2f}</b><b>SL {signal["Stop Loss"]:,.2f}</b><b>TARGET {signal["Target"]:,.2f}</b></div>'
            f'<div style="font-size:11px;margin-top:4px">SPOT INDEX LEVELS · VOLUME NOT AVAILABLE · Completed {signal["Latest Completed Candle (IST)"]} IST</div></div>',
            unsafe_allow_html=True,
        )
else:
    st.info("No qualified index signals right now. A valid 5-minute reversal, immediate 1-minute close confirmation, and alignment with that index's own LTP versus today's open are required.")
    rejected = [f'{row["Index"]}: {row["Reason"]}' for row in index_rows if row["Signal"] not in ("NO SIGNAL", "OUTSIDE SESSION")]
    if rejected:
        st.caption(" · ".join(rejected[:3]))


# Scan NIFTY 50 stocks concurrently with bounded workers.
with ThreadPoolExecutor(max_workers=8) as executor:
    rows = list(executor.map(
        lambda item: scan_stock(item[0], item[1], index_quotes.get("NIFTY 50", {}).get("direction", "UNAVAILABLE")),
        STOCKS,
    ))
result = pd.DataFrame(rows)

# Keep the latest confirmed signal per stock until a fresh confirmed signal replaces it.
if "retained_signals" not in st.session_state:
    st.session_state.retained_signals = []
nifty_direction = index_quotes.get("NIFTY 50", {}).get("direction", "UNAVAILABLE")
retained_by_symbol = {item["Symbol"]: item for item in st.session_state.retained_signals if market_direction_allows_signal(item.get("Signal", ""), nifty_direction)}
for _, candidate in result.iterrows():
    symbol = candidate["Symbol"]
    if symbol in retained_by_symbol:
        for field in ("Today Open", "LTP"):
            if pd.notna(candidate.get(field)):
                retained_by_symbol[symbol][field] = candidate[field]
    if candidate["Signal"] in ("BUY", "SELL"):
        retained_by_symbol[symbol] = candidate.to_dict()
st.session_state.retained_signals = sorted(retained_by_symbol.values(), key=lambda item: pd.to_datetime(item.get("Signal Time (IST)"), format="%d %b %Y %H:%M:%S", errors="coerce"), reverse=True)
top_signals = pd.DataFrame(st.session_state.retained_signals)
if top_signals.empty:
    top_signals = pd.DataFrame(columns=result.columns.tolist())

def filter_category(row: dict) -> str:
    """Map scanner rejection reasons to the same short labels for NSE and MCX."""
    reason = str(row.get("Reason", "")).lower()
    signal = str(row.get("Signal", ""))
    if signal == "NO DATA":
        return "Insufficient candle data"
    if signal == "ERROR":
        return "Data request error"
    if "09:00 opening candle" in reason:
        return "09:00 opening candle missing"
    if "09:15" in reason or "opening candle is missing" in reason:
        return "NSE opening candle missing"
    if "missing inside" in reason or "belong to today's" in reason or "must all belong" in reason:
        return "Incomplete current-session candle sequence"
    if "preceding pattern candle" in reason:
        return "Reversal-candle volume not confirmed"
    if "breakout" in reason and "volume" in reason:
        return "Breakout volume below 1.75x five-candle average"
    if "immediate" in reason and "breakout" in reason or "next completed candle did not close" in reason:
        return "Immediate breakout not confirmed"
    if "today's open" in reason or "daily open" in reason:
        return "Price on wrong side of daily open"
    if "stop-loss" in reason or signal == "INVALID SETUP":
        return "Invalid stop-loss / risk setup"
    if signal == "OUTSIDE SESSION":
        return "Outside scanner session"
    return "No qualifying reversal pattern"


def render_filter_summary(rows: list[dict]) -> None:
    """Show the three most common rejection reasons without a diagnostic table."""
    if not rows:
        return
    counts = pd.Series([filter_category(row) for row in rows]).value_counts()
    st.caption("Why no signal: " + " · ".join(
        f"{label}: {count}" for label, count in counts.head(3).items()
    ))


st.subheader("🇮🇳 NSE · NIFTY 50")
st.caption("Latest 6 confirmed stock signals · retained until a fresh confirmed signal replaces each stock")
st.caption("NSE stocks: 5-minute reversal + immediate 1-minute confirmation · either timeframe can satisfy the 1.75x volume test · NIFTY direction and own today's-open alignment")
if top_signals.empty:
    st.info("No qualified NSE 5m reversal + immediate 1m confirmation signals right now.")
    render_filter_summary(result.to_dict("records"))
else:
    st.caption(f"Showing {min(len(top_signals), 6)} latest confirmed NIFTY 50 stock signals")
    for rank, (_, signal) in enumerate(top_signals.head(6).iterrows(), start=1):
        is_buy = signal["Signal"] == "BUY"
        css_class = "signal-buy" if is_buy else "signal-sell"
        display_signal = "BUY" if is_buy else "SELL"
        op, px = signal.get("Today Open"), signal.get("LTP")
        move = (px - op) if op is not None and px is not None else None
        move_line = f'Today open: ₹{move:+,.2f} ({move / op * 100:+.2f}%)' if move is not None and op else 'Today open movement unavailable'
        st.markdown(
            f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Stock"]} ({signal["Symbol"]})</b><b>{display_signal}</b></div>'
            f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Signal Name"]} · {signal["Signal Time (IST)"]}</div>'
            f'<div style="font-size:11px;font-weight:700">{move_line}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY ₹{signal["Entry"]:,.2f}</b><b>SL ₹{signal["Stop Loss"]:,.2f}</b><b>TARGET ₹{signal["Exit / Target (1:2)"]:,.2f}</b></div>'
            f'<div style="font-size:11px;margin-top:4px">QTY {int(signal["Position Size (shares)"])} shares · Vol {signal["Volume vs avg prior 5x"]:.2f}× · Age {signal["Signal Age (min)"]:.1f} min</div></div>',
            unsafe_allow_html=True,
        )

def completed_mcx_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Return fully closed 5-minute MCX candles in IST."""
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    if "Volume" not in frame.columns:
        frame["Volume"] = float("nan")
    frame = frame[required + ["Volume"]].apply(pd.to_numeric, errors="coerce").dropna(subset=required).sort_index()
    if not validate_ohlcv(frame):
        return pd.DataFrame()
    return frame[(frame.index + pd.Timedelta("5min")) <= pd.Timestamp.now(tz=IST)]


@st.cache_data(ttl=60, show_spinner=False)
def load_mcx_contracts():
    return get_mcx_front_contracts()


@st.cache_data(ttl=60, show_spinner=False)
def load_mcx_history(security_id: str):
    return completed_mcx_candles(get_mcx_history(security_id, interval="5", days=5))


def scan_mcx_contract(contract: dict) -> dict:
    now = datetime.now(IST)
    result = {
        "Instrument": contract["Instrument"], "Contract": contract["Contract"],
        "Expiry": str(contract["Expiry"]), "Signal": "NO SIGNAL", "Pattern": "—",
        "Timeframe": "15m reversal + 5m confirmation", "Entry": None, "Stop Loss": None, "Target": None,
        "Signal Age (min)": None, "Volume vs avg prior 5x": None,
        "Feed Status": "NO DATA", "Latest Completed Candle (IST)": None,
        "Reason": "No completed 15-minute reversal and immediate 5-minute confirmation",
        "Pattern Volume OK": None, "Breakout Volume OK": None,
        "Pattern Candle (IST)": None, "Pattern OHLC": None,
        "Confirmation Candle (IST)": None, "Confirmation OHLC": None,
        "Today Open": None, "LTP": None,
    }
    try:
        five_min = load_mcx_history(str(contract["Security ID"]))
        if five_min is None or five_min.empty:
            result.update({"Signal": "NO DATA", "Feed Status": "NO DATA", "Reason": "Dhan returned no usable completed 5-minute candles"})
            return result
        result["Feed Status"] = "CONNECTED"
        today = now.date()
        today_5m = five_min[[ts.date() == today for ts in five_min.index]].copy()
        if today_5m.empty or today_5m.index[0].time().replace(tzinfo=None) != time(9, 0):
            result.update({"Signal": "FILTERED", "Reason": "MCX 09:00 opening candle unavailable; daily-open alignment cannot be verified"})
            return result
        commodity_open = float(today_5m["Open"].iloc[0])
        result["Today Open"] = commodity_open
        result["LTP"] = float(today_5m["Close"].iloc[-1])
        result["Latest Completed Candle (IST)"] = (five_min.index[-1] + pd.Timedelta("5min")).strftime("%d %b %Y %H:%M")

        fifteen_min = aggregate_completed_15m_candles(today_5m)
        if len(fifteen_min) < 6:
            result.update({"Signal": "NO DATA", "Reason": f"Only {len(fifteen_min)} complete 15-minute candles are available; six are required"})
            return result
        recent_15m = fifteen_min.iloc[-6:]
        if any(ts.date() != today for ts in recent_15m.index) or not has_consecutive_bars(recent_15m.index, 15):
            result.update({"Signal": "FILTERED", "Reason": "The latest six 15-minute setup/volume candles must be consecutive and belong to today's MCX session"})
            return result

        # The latest complete 15-minute candle is the reversal candle. Its
        # immediate next 5-minute candle (not a later 5-minute candle) confirms it.
        pattern_start = fifteen_min.index[-1]
        pattern_end = pattern_start + pd.Timedelta("15min")
        confirmation_start = pattern_end
        if confirmation_start not in today_5m.index:
            result.update({"Signal": "NO SIGNAL", "Reason": "Waiting for the immediate 5-minute candle after the 15-minute reversal to complete"})
            return result
        confirmation = today_5m.loc[confirmation_start]
        pattern_bar = fifteen_min.iloc[-1]
        p3, p2, p1 = [fifteen_min.iloc[i] for i in (-4, -3, -2)]
        confirmation_end = confirmation_start + pd.Timedelta("5min")
        result["Pattern Candle (IST)"] = pattern_start.strftime("%d %b %Y %H:%M")
        result["Pattern OHLC"] = candle_ohlc_text(pattern_bar)
        result["Confirmation Candle (IST)"] = confirmation_start.strftime("%d %b %Y %H:%M")
        result["Confirmation OHLC"] = candle_ohlc_text(confirmation)
        result["Signal Age (min)"] = round(max(0.0, (pd.Timestamp.now(tz=IST) - confirmation_end).total_seconds() / 60), 1)

        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            return result
        pattern, direction, stop, reason = setup
        result["Pattern"] = pattern
        close = float(confirmation["Close"])
        if not confirm_immediate_breakout(direction, close, float(pattern_bar["Close"])):
            result.update({"Signal": "FILTERED", "Reason": f"15-minute {pattern} rejected: immediate 5-minute confirmation close did not finish strictly {'above' if direction == 'BUY' else 'below'} the 15-minute reversal close"})
            return result
        if direction == "BUY" and close <= commodity_open:
            result.update({"Signal": "FILTERED", "Reason": "BUY blocked: 5-minute confirmation close must be above today's MCX open"})
            return result
        if direction == "SELL" and close >= commodity_open:
            result.update({"Signal": "FILTERED", "Reason": "SELL blocked: 5-minute confirmation close must be below today's MCX open"})
            return result

        # Compare the 15-minute reversal volume with its five preceding 15m
        # candles, and the 5-minute confirmation volume with its five preceding
        # 5m candles. Either independent test may qualify the setup.
        pattern_prior_volumes = pd.to_numeric(fifteen_min["Volume"].iloc[-6:-1], errors="coerce")
        pattern_volume_ok, pattern_volume_multiple = confirm_breakout_volume(pattern_prior_volumes, pattern_bar["Volume"])
        confirmation_position = today_5m.index.get_loc(confirmation_start)
        if isinstance(confirmation_position, slice) or confirmation_position < 5:
            result.update({"Signal": "FILTERED", "Reason": "Five preceding completed 5-minute candles are unavailable for confirmation-volume validation"})
            return result
        if not has_consecutive_bars(today_5m.index[confirmation_position - 5:confirmation_position + 1], 5):
            result.update({"Signal": "FILTERED", "Reason": "The immediate 5-minute confirmation and its five volume-baseline candles must be consecutive"})
            return result
        confirmation_prior_volumes = pd.to_numeric(today_5m["Volume"].iloc[confirmation_position - 5:confirmation_position], errors="coerce")
        breakout_volume_ok, confirmation_volume_multiple = confirm_breakout_volume(confirmation_prior_volumes, confirmation["Volume"])
        result["Pattern Volume OK"] = pattern_volume_ok
        result["Breakout Volume OK"] = breakout_volume_ok
        if not confirm_either_volume(pattern_volume_ok, breakout_volume_ok):
            result.update({"Signal": "FILTERED", "Reason": "Neither the 15-minute reversal nor immediate 5-minute confirmation volume exceeded 1.75x its own preceding-five-candle average"})
            return result
        if not valid_stop_for_direction(direction, close, stop):
            result.update({"Signal": "INVALID SETUP", "Reason": "15-minute pattern stop-loss is on the wrong side of the 5-minute confirmation entry"})
            return result
        risk = abs(close - float(stop))
        if risk <= 0:
            result.update({"Signal": "INVALID SETUP", "Reason": "Confirmation entry and 15-minute pattern stop-loss are equal"})
            return result
        ratios = [value for value in (pattern_volume_multiple, confirmation_volume_multiple) if value is not None]
        result.update({
            "Signal": direction, "Entry": round(close, 2), "Stop Loss": round(float(stop), 2),
            "Target": round(close + 2 * risk if direction == "BUY" else close - 2 * risk, 2),
            "Volume vs avg prior 5x": round(max(ratios), 2) if ratios else None,
            "Reason": f"{reason}; 15-minute reversal confirmed by immediate 5-minute close",
        })
        return result
    except Exception as exc:
        result.update({"Signal": "NO DATA", "Feed Status": "ERROR", "Reason": f"MCX Dhan history unavailable: {str(exc)[:160]}"})
        return result



st.subheader("🟠 MCX · COMMODITIES")
st.caption("15-minute completed reversal + immediate 5-minute close confirmation · volume-confirmed · structure-based stop · 1:2 target")


if mcx_session_active:
    try:
        contracts = load_mcx_contracts().to_dict("records")
        if not contracts:
            raise RuntimeError("Dhan returned no active MCX front contracts")
        with ThreadPoolExecutor(max_workers=4) as executor:
            mcx_rows = list(executor.map(scan_mcx_contract, contracts))
        connected_count = sum(row.get("Feed Status") == "CONNECTED" for row in mcx_rows)
        error_count = sum(row.get("Feed Status") == "ERROR" for row in mcx_rows)
        no_data_count = sum(row.get("Feed Status") == "NO DATA" for row in mcx_rows)
        candle_times = [row["Latest Completed Candle (IST)"] for row in mcx_rows if row.get("Latest Completed Candle (IST)")]
        if candle_times:
            parsed_times = sorted(pd.to_datetime(value, format="%d %b %Y %H:%M") for value in candle_times)
            earliest_candle = parsed_times[0].strftime("%d %b %Y %H:%M")
            latest_candle = parsed_times[-1].strftime("%d %b %Y %H:%M")
            if earliest_candle == latest_candle:
                st.caption(f"MCX latest completed candle: {latest_candle} IST")
            else:
                st.caption(f"MCX completed-candle range: {earliest_candle}–{latest_candle} IST")
        else:
            st.caption("MCX latest completed candle: unavailable")
        if connected_count == len(mcx_rows):
            st.caption(f"MCX feed: CONNECTED · {connected_count}/{len(mcx_rows)} contracts synchronized")
        elif connected_count:
            st.warning(f"MCX feed: DEGRADED · {connected_count}/{len(mcx_rows)} contracts synchronized")
        elif error_count:
            st.error(f"MCX feed: ERROR · {error_count}/{len(mcx_rows)} contract requests failed")
        else:
            st.warning(f"MCX feed: NO DATA · 0/{len(mcx_rows)} contracts synchronized")
        if error_count and connected_count == 0:
            examples = [row["Reason"] for row in mcx_rows if row.get("Feed Status") == "ERROR"][:2]
            st.caption("Feed error: " + " · ".join(examples))
        if "retained_mcx_signals" not in st.session_state:
            st.session_state.retained_mcx_signals = {}
        for candidate in mcx_rows:
            old = st.session_state.retained_mcx_signals.get(candidate["Contract"])
            if old:
                old.update({"Today Open": candidate.get("Today Open", old.get("Today Open")), "LTP": candidate.get("LTP", old.get("LTP"))})
            if candidate["Signal"] in ("BUY", "SELL"):
                st.session_state.retained_mcx_signals[candidate["Contract"]] = candidate
        mcx_signals = sorted(st.session_state.retained_mcx_signals.values(), key=lambda item: pd.to_datetime(item.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)
        st.markdown("#### MCX BUY / SELL SIGNALS")
        if not mcx_signals:
            st.info("No qualified MCX 5-minute signals right now.")

            render_filter_summary(mcx_rows)
        else:
            st.caption(f"Showing {min(len(mcx_signals), 6)} latest confirmed MCX signals")
            for rank, signal in enumerate(mcx_signals[:6], start=1):
                css_class = "signal-buy" if signal["Signal"] == "BUY" else "signal-sell"
                op, px = signal.get("Today Open"), signal.get("LTP")
                move = (px - op) if op is not None and px is not None else None
                move_line = f'Today open: ₹{move:+,.2f} ({move / op * 100:+.2f}%)' if move is not None and op else 'Today open movement unavailable'
                st.markdown(
                    f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Instrument"]} ({signal["Contract"]})</b><b>{signal["Signal"]}</b></div>'
                    f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Pattern"]} · 15m reversal + 5m confirmation · Age {signal["Signal Age (min)"]:.1f} min</div>'
                    f'<div style="font-size:11px;font-weight:700">{move_line}</div>'
                    f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY ₹{signal["Entry"]:,.2f}</b><b>SL ₹{signal["Stop Loss"]:,.2f}</b><b>TARGET ₹{signal["Target"]:,.2f}</b></div>'
                    f'<div style="font-size:11px;margin-top:4px">Breakout volume {signal["Volume vs avg prior 5x"]:.2f}× · 5m confirmed {signal["Confirmation Candle (IST)"]} IST</div></div>',
                    unsafe_allow_html=True,
                )
    except Exception as exc:
        st.error(f"Dhan MCX live data unavailable: {type(exc).__name__}: {str(exc)[:220]}")
        st.caption("The MCX panel retries automatically. NSE scanning continues independently.")
else:
    mcx_signals = sorted(st.session_state.get("retained_mcx_signals", {}).values(), key=lambda item: pd.to_datetime(item.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)[:6]
    st.markdown("#### MCX BUY / SELL SIGNALS")
    st.info("MCX scanner is outside its 09:00–21:30 IST operating window.")



# Unified candle diagnostics for every scanner segment. This table makes it
# possible to compare the exact Dhan pattern/confirmation candles with a broker chart.
diagnostic_rows = []
for segment, rows, instrument_key, pattern_key, confirmation_key in [
    ("NSE STOCK", result.to_dict("records"), "Symbol", "Signal Name", "Confirmation Candle (IST)"),
    ("NSE INDEX", index_rows, "Index", "Pattern", "Confirmation Candle (IST)"),
    ("MCX", mcx_rows, "Contract", "Pattern", "Confirmation Candle (IST)"),
]:
    for row in rows:
        pattern_time = row.get("Pattern Candle (IST)")
        if not pattern_time:
            continue
        diagnostic_rows.append({
            "Segment": segment,
            "Instrument": row.get(instrument_key),
            "Pattern": row.get(pattern_key, row.get("Pattern", "—")),
            "Pattern Candle (IST)": pattern_time,
            "Pattern OHLC": row.get("Pattern OHLC"),
            "Confirmation Candle (IST)": row.get(confirmation_key),
            "Confirmation OHLC": row.get("Confirmation OHLC"),
            "Pattern Volume OK": row.get("Pattern Volume OK"),
            "Pattern Volume vs prior 5x": row.get("Pattern Volume vs prior 5x"),
            "Breakout Volume OK": row.get("Breakout Volume OK"),
            "Result": row.get("Signal"),
            "Reason": row.get("Reason"),
        })
with st.expander("Candle diagnostics · NSE stocks, indices and MCX", expanded=False):
    if diagnostic_rows:
        st.dataframe(pd.DataFrame(diagnostic_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No complete pattern/confirmation candle pair is available yet.")



# Optional browser sound alert when a genuinely new qualified NSE or MCX signal appears.
nse_sound_ids = [
    f'NSE|{row["Symbol"]}|{row["Signal"]}|{row["Signal Time (IST)"]}'
    for _, row in top_signals.iterrows()
] if not top_signals.empty else []
mcx_sound_ids = [
    f'MCX|{row["Contract"]}|{row["Signal"]}|{row["Pattern"]}|{row["Entry"]}'
    for row in mcx_signals
] if "mcx_signals" in locals() else []
index_sound_ids = [
    f'INDEX|{row["Index"]}|{row["Signal"]}|{row["Pattern"]}|{row["Latest Completed Candle (IST)"]}'
    for row in index_signals
]
sound_signal_ids = json.dumps(index_sound_ids + nse_sound_ids + mcx_sound_ids)
sound_html = f"""
<div style="font-family:Arial,sans-serif;color:var(--text-color);display:flex;align-items:center;gap:10px;flex-wrap:wrap">
  <button id="sound-enable" style="padding:7px 12px;border-radius:7px;border:1px solid #299764;background:#123b2b;color:#fff;cursor:pointer">Enable signal sound</button>
  <button id="sound-disable" style="padding:7px 12px;border-radius:7px;border:1px solid #888;background:transparent;color:var(--text-color);cursor:pointer">Disable</button>
  <span id="sound-status" style="font-size:12px">Sound alerts off</span>
</div>
<script>
(() => {{
  const ids = {sound_signal_ids};
  const enabledKey = "marketpulse_signal_sound_enabled";
  const seenKey = "marketpulse_seen_signal_ids";
  let enabled = localStorage.getItem(enabledKey) === "1";
  const status = document.getElementById("sound-status");
  const enable = document.getElementById("sound-enable");
  const disable = document.getElementById("sound-disable");
  let audio = null;
  function beep() {{
    try {{
      audio = audio || new (window.AudioContext || window.webkitAudioContext)();
      if (audio.state === "suspended") audio.resume();
      const now = audio.currentTime;
      [0, 0.22].forEach((offset) => {{
        const osc = audio.createOscillator();
        const gain = audio.createGain();
        osc.type = "sine"; osc.frequency.value = 880;
        gain.gain.setValueAtTime(0.0001, now + offset);
        gain.gain.exponentialRampToValueAtTime(0.45, now + offset + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.16);
        osc.connect(gain); gain.connect(audio.destination);
        osc.start(now + offset); osc.stop(now + offset + 0.17);
      }});
    }} catch (e) {{ status.textContent = "Sound unavailable in this browser"; }}
  }}
  function showStatus() {{ status.textContent = enabled ? "Sound alerts ON · Indices + NSE + MCX" : "Sound alerts off"; }}
  enable.addEventListener("click", () => {{
    enabled = true; localStorage.setItem(enabledKey, "1"); showStatus(); beep();
  }});
  disable.addEventListener("click", () => {{
    enabled = false; localStorage.setItem(enabledKey, "0"); showStatus();
  }});
  let previous = [];
  try {{ previous = JSON.parse(localStorage.getItem(seenKey) || "null"); }} catch (e) {{}}
  if (Array.isArray(previous)) {{
    const old = new Set(previous);
    const hasNew = ids.some(id => !old.has(id));
    if (enabled && hasNew) beep();
  }}
  localStorage.setItem(seenKey, JSON.stringify(ids));
  showStatus();
}})();
</script>
"""
components.html(sound_html, height=55)

st.caption("Verify every setup with your broker before trading. Risk can exceed the planned amount due to gaps, slippage and charges.")

# Rotate a traditional Lakshmi/Ganesha mantra by IST calendar day.
# The same mantra remains visible throughout each local day.
daily_mantras = [
    ("श्री महालक्ष्मी मंत्र", "ॐ श्रीं महालक्ष्म्यै नमः", "Om Shreem Mahalakshmyai Namah", "A prayer to Goddess Lakshmi for prosperity, steadiness and wellbeing."),
    ("गणेश बीज मंत्र", "ॐ गं गणपतये नमः", "Om Gam Ganapataye Namah", "A prayer to Lord Ganesha for wisdom and the removal of obstacles."),
    ("लक्ष्मी मंत्र", "ॐ ह्रीं श्रीं लक्ष्मीभ्यो नमः", "Om Hreem Shreem Lakshmibhyo Namah", "A traditional prayer invoking Lakshmi's grace and abundance."),
    ("गणेश प्रार्थना", "वक्रतुण्ड महाकाय सूर्यकोटि समप्रभ । निर्विघ्नं कुरु मे देव सर्वकार्येषु सर्वदा ॥", "Vakratunda Mahakaya…", "A prayer for clarity and an obstacle-free path."),
    ("महालक्ष्मी प्रार्थना", "नमस्तेऽस्तु महामाये श्रीपीठे सुरपूजिते । शङ्खचक्रगदाहस्ते महालक्ष्मि नमोऽस्तुते ॥", "Namastestu Mahamaye…", "A traditional salutation to Mahalakshmi."),
    ("गणेश गायत्री मंत्र", "ॐ एकदन्ताय विद्महे वक्रतुण्डाय धीमहि । तन्नो दन्तिः प्रचोदयात् ॥", "Om Ekadantaya Vidmahe…", "A prayer for discernment, focus and right understanding."),
    ("लक्ष्मी बीज मंत्र", "ॐ श्रीं नमः", "Om Shreem Namah", "A short devotional invocation to Lakshmi."),
    ("गणेश मंत्र", "ॐ श्री गणेशाय नमः", "Om Shri Ganeshaya Namah", "A respectful invocation to Lord Ganesha before beginning work."),
    ("धन-समृद्धि प्रार्थना", "ॐ महालक्ष्म्यै च विद्महे विष्णुपत्न्यै च धीमहि । तन्नो लक्ष्मीः प्रचोदयात् ॥", "Om Mahalakshmyai Cha Vidmahe…", "A Lakshmi prayer for prosperity guided by wisdom."),
    ("गणेश मंगलाचरण", "गजाननं भूतगणादि सेवितं कपित्थजम्बूफलचारुभक्षणम् । उमासुतं शोकविनाशकारकं नमामि विघ्नेश्वरपादपङ्कजम् ॥", "Gajananam Bhutaganadi…", "A traditional salutation to Ganesha, the remover of obstacles."),
    ("लक्ष्मी नमस्कार", "ॐ आद्यलक्ष्म्यै नमः", "Om Adya Lakshmyai Namah", "A devotional salutation to Adi Lakshmi."),
    ("गणेश नमस्कार", "ॐ विघ्नेश्वराय नमः", "Om Vighneshwaraya Namah", "A prayer to the Lord who helps overcome obstacles."),
    ("धनलक्ष्मी प्रार्थना", "ॐ धनलक्ष्म्यै नमः", "Om Dhanalakshmyai Namah", "A devotional salutation to Dhana Lakshmi."),
    ("सिद्धि विनायक मंत्र", "ॐ सिद्धिविनायकाय नमः", "Om Siddhivinayakaya Namah", "A prayer for success through right effort and good judgement."),
]
day_number = datetime.now(IST).timetuple().tm_yday
mantra_name, mantra_script, mantra_transliteration, mantra_meaning = daily_mantras[(day_number - 1) % len(daily_mantras)]
st.markdown(
    f"""
    <div style="text-align:center; padding:24px 12px 34px; margin-top:12px; border-top:1px solid rgba(160,160,160,.18);">
      <div style="font-size:27px; line-height:1.5;">🙏 🪷</div>
      <div style="font-size:12px; color:#A8A8A8; letter-spacing:.08em; margin-top:5px;">TODAY'S DEVOTIONAL MANTRA · {now.strftime('%d %b %Y')}</div>
      <div style="font-size:17px; font-weight:700; color:#F2C66D; margin-top:10px;">{mantra_name}</div>
      <div style="font-size:20px; line-height:1.8; font-weight:600; margin:8px auto; max-width:850px;">{mantra_script}</div>
      <div style="font-size:13px; color:#A8A8A8; margin-top:5px;">{mantra_transliteration}</div>
      <div style="font-size:13px; color:var(--text-color); opacity:.85; margin:9px auto 0; max-width:700px;">{mantra_meaning}</div>
      <div style="font-size:14px; color:#A8A8A8; margin-top:12px;">शुभ लाभ • श्री गणेशाय नमः • श्री महालक्ष्म्यै नमः 🙏</div>
      <div style="font-size:15px; line-height:1.7; font-weight:600; color:#F2C66D; margin:14px auto 0; max-width:760px;">{wealth_prayer}</div>
      <div style="font-size:11px; color:#A8A8A8; margin-top:10px;">For devotion and positive focus; trading outcomes depend on risk management and market conditions.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
