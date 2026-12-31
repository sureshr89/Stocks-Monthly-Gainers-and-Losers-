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
from dhan_data import get_dhan_client, get_dhan_history, get_mcx_front_contracts, get_mcx_history, get_mcx_option_expiries, get_mcx_option_chain, get_mcx_option_metadata, get_mcx_option_history, get_index_history, get_all_index_quotes, get_index_option_expiries, get_index_option_chain, get_index_option_metadata, get_index_option_history

from trader_mindset import get_daily_trader_mindset
from dhan_data import get_nifty_front_future_contract, get_nifty_future_history
from nifty_direction_engine import evaluate_nifty_direction

from scanner_logic import (classify_trade_status, detect_reversal_setup, detect_mcx_reversal_setup, parse_constituents_csv, valid_stop_for_direction, confirm_breakout_volume, validate_ohlcv, has_consecutive_bars, validate_ohlc, market_direction_allows_signal, reversal_close_aligned, aggregate_completed_15m_candles, select_mcx_option_contract, calculate_option_position_size, select_next_mcx_option_expiry)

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

# A signal is valid for at most ten minutes from its signal timestamp.
SIGNAL_MAX_AGE = pd.Timedelta(minutes=10)


def signal_has_expired(signal: dict, timestamp_field: str) -> bool:
    """Fail closed for missing timestamps; expire signals at ten minutes."""
    stamp = pd.to_datetime(signal.get(timestamp_field), dayfirst=True, errors="coerce")
    if pd.isna(stamp):
        return True
    now = pd.Timestamp.now(tz=IST).tz_localize(None)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert(IST).tz_localize(None)
    return now - stamp >= SIGNAL_MAX_AGE


# Keep active signal cards across trading-date boundaries. Their lifecycle ends
# only when the monitored price reaches the existing structural SL or target.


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


@st.cache_data(ttl=75, show_spinner=False)
def load_history(symbol: str, interval: str = "5") -> pd.DataFrame:
    minutes = int(interval)
    return completed_intraday_candles(get_dhan_history(symbol, days=7, interval=interval), minutes=minutes)



INDEX_NAMES = ["NIFTY 50", "BANK NIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY"]

@st.cache_data(ttl=75, show_spinner=False)
def load_index_history(index_name: str, interval: str = "5") -> pd.DataFrame:
    minutes = int(interval)
    frame = get_index_history(index_name, interval=interval)
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    frame = frame[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce").dropna()
    if not validate_ohlc(frame):
        return pd.DataFrame()
    return frame[(frame.index + pd.Timedelta(minutes=minutes)) <= pd.Timestamp.now(tz=IST)]




@st.cache_data(ttl=45, show_spinner=False)
def load_nifty_spot_candles():
    frame = get_index_history("NIFTY 50", interval="1")
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    frame = frame[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce").dropna()
    if not validate_ohlc(frame):
        return pd.DataFrame()
    return frame[(frame.index + pd.Timedelta(minutes=1)) <= pd.Timestamp.now(tz=IST)]


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_nifty_future_contract():
    return get_nifty_front_future_contract()


@st.cache_data(ttl=45, show_spinner=False)
def load_nifty_future_candles():
    frame = get_nifty_future_history(
        load_nifty_future_contract()["Security ID"], interval="1", days=5
    )
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    frame[required] = frame[required].apply(pd.to_numeric, errors="coerce")
    if "OI" not in frame.columns:
        frame["OI"] = float("nan")
    frame["OI"] = pd.to_numeric(frame["OI"], errors="coerce")
    frame = frame.dropna(subset=required).sort_index()
    if not validate_ohlcv(frame[required]):
        return pd.DataFrame()
    return frame[(frame.index + pd.Timedelta(minutes=1)) <= pd.Timestamp.now(tz=IST)]


def scan_nifty_direction(index_quote: dict) -> dict:
    """Build the NIFTY-only multi-factor decision from Dhan spot, futures and option-chain data."""
    result = {
        "Index": "NIFTY 50", "Signal": "NO TRADE",
        "Pattern": "OI + futures volume + options flow + VWAP",
        "Bullish Score": 0, "Bearish Score": 0, "Confidence": 0,
        "Entry": None, "Stop Loss": None, "Target": None,
        "Target 1": None, "Target 2": None, "Target 3": None,
        "Latest Completed Candle (IST)": None, "Signal Age (min)": None,
        "Today Open": index_quote.get("open"), "LTP": index_quote.get("ltp"),
        "Reason": "NIFTY directional engine is waiting for live Dhan data",
        "Components": {},
    }
    now = datetime.now(IST)
    if not (time(9, 15) <= now.time().replace(tzinfo=None) < time(15, 30)):
        result["Reason"] = "NIFTY directional engine operates 09:15–15:30 IST."
        return result
    try:
        spot = load_nifty_spot_candles()
        futures = load_nifty_future_candles()
        expiries = load_index_option_expiries("NIFTY 50")
        expiry = select_next_mcx_option_expiry(expiries, now.date(), min_days=1)
        if expiry is None:
            result["Reason"] = "No eligible NIFTY option expiry remains beyond today."
            return result
        chain = load_index_option_chain("NIFTY 50", expiry)
        previous = st.session_state.get("nifty_option_chain_snapshot")
        if previous:
            captured = pd.to_datetime(previous.get("captured_at"), errors="coerce")
            if pd.isna(captured) or captured.date() != now.date():
                previous = None
        previous_close = index_quote.get("previous_close")
        if previous_close is None:
            result["Reason"] = "NIFTY previous close is unavailable; directional scoring is disabled."
            return result
        result = evaluate_nifty_direction(
            spot, futures, chain, previous, float(previous_close), now=now
        )
        current_snapshot = result.pop("Current Chain Snapshot", None)
        if current_snapshot and current_snapshot.get("strikes"):
            st.session_state["nifty_option_chain_snapshot"] = current_snapshot
        future_contract = load_nifty_future_contract()
        result.update({
            "Index": "NIFTY 50",
            "Pattern": "Multi-factor OI + futures volume",
            "Today Open": index_quote.get("open"),
            "LTP": result.get("Entry") or index_quote.get("ltp"),
            "Future Contract": future_contract.get("Contract"),
            "Future Expiry": future_contract.get("Expiry"),
            "Option Chain Expiry": expiry,
            "Target": result.get("Target 2"),
        })
        return result
    except Exception as exc:
        result["Reason"] = (
            "NIFTY Dhan inputs temporarily unavailable; no signal generated. "
            f"Diagnostic: {type(exc).__name__}: {str(exc)[:160]}"
        )
        return result

@st.cache_data(ttl=45, show_spinner=False)
def scan_index(index_name: str, market_direction: str = "UNAVAILABLE") -> dict:
    now = datetime.now(IST)
    result = {"Index": index_name, "Market Direction": market_direction, "Signal": "NO SIGNAL", "Pattern": "—",
        "Entry": None, "Stop Loss": None, "Target": None, "Signal Age (min)": None,
        "Latest Completed Candle (IST)": None, "Pattern Candle (IST)": None, "Pattern OHLC": None,
        "Reason": "No qualified completed 5-minute reversal pattern"}
    if not (time(9, 15) <= now.time().replace(tzinfo=None) < time(15, 30)):
        result.update({"Signal": "OUTSIDE SESSION", "Reason": "Index scanner window is 09:15–15:30 IST"})
        return result
    try:
        candles = load_index_history(index_name, interval="5")
        if candles is None or candles.empty:
            result.update({"Signal": "NO DATA", "Reason": "Dhan returned no valid completed 5-minute index candles"})
            return result
        previous_days = candles[[ts.date() < now.date() for ts in candles.index]]
        today_candles = candles[[ts.date() == now.date() for ts in candles.index]]
        if previous_days.empty:
            result.update({"Signal": "NO DATA", "Reason": "Previous trading-day index close is unavailable"})
            return result
        previous_day = previous_days.index[-1].date()
        previous_day_close = float(previous_days[previous_days.index.date == previous_day]["Close"].iloc[-1])
        result["Previous Day Close"] = previous_day_close
        if today_candles.empty or today_candles.index[0].time().replace(tzinfo=None) != time(9, 15):
            result.update({"Signal": "FILTERED", "Reason": "09:15 index opening candle unavailable; daily-open alignment cannot be verified"})
            return result
        if len(today_candles) < 5:
            result.update({"Signal": "NO DATA", "Reason": "At least five completed 5-minute index candles are required"})
            return result
        recent = today_candles.iloc[-5:]
        if not has_consecutive_bars(recent.index, 5):
            result.update({"Signal": "FILTERED", "Reason": "The five 5-minute reversal-pattern candles must be consecutive"})
            return result
        pattern_bar = today_candles.iloc[-1]
        pattern_time = today_candles.index[-1]
        signal_end = pattern_time + pd.Timedelta("5min")
        result["Pattern Candle (IST)"] = pattern_time.strftime("%d %b %Y %H:%M")
        result["Pattern OHLC"] = candle_ohlc_text(pattern_bar)
        result["Latest Completed Candle (IST)"] = signal_end.strftime("%d %b %Y %H:%M")
        result["Signal Age (min)"] = round(max(0.0, (pd.Timestamp.now(tz=IST) - signal_end).total_seconds() / 60), 1)
        p3, p2, p1 = [today_candles.iloc[i] for i in (-4, -3, -2)]
        result["Previous Candle OHLC"] = candle_ohlc_text(p1)
        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            return result
        pattern, direction, stop, reason = setup
        result["Pattern"] = pattern
        entry = float(pattern_bar["Close"])
        index_open = float(today_candles["Open"].iloc[0])
        result["Today Open"] = index_open
        result["LTP"] = entry
        if not reversal_close_aligned(direction, entry, previous_day_close, index_open) and direction == "BUY":
            result.update({"Signal": "FILTERED", "Reason": "BUY requires the completed reversal close to be above both the previous trading-day close and today's 09:15 open"})
            return result
        if not reversal_close_aligned(direction, entry, previous_day_close, index_open) and direction == "SELL":
            result.update({"Signal": "FILTERED", "Reason": "SELL requires the completed reversal close to be below both the previous trading-day close and today's 09:15 open"})
            return result
        if not valid_stop_for_direction(direction, entry, stop):
            result.update({"Signal": "INVALID SETUP", "Reason": "Pattern stop-loss is on the wrong side of index reversal close"})
            return result
        risk = abs(entry - float(stop))
        if not pd.notna(risk) or risk <= 0:
            result.update({"Signal": "INVALID SETUP", "Reason": "Index reversal close and stop-loss are equal or invalid"})
            return result
        result.update({"Signal": direction, "Entry": entry, "Stop Loss": float(stop),
            "Target": entry + 2 * risk if direction == "BUY" else entry - 2 * risk,
            "Reason": f"{reason}; completed 5-minute reversal candle only; spot-index volume filter unavailable"})
        return result
    except Exception as exc:
        result.update({"Signal": "NO DATA", "Reason": f"Dhan index history unavailable: {type(exc).__name__}: {str(exc)[:160]}"})
        return result



@st.cache_data(ttl=45, show_spinner=False)
def scan_stock(name: str, symbol: str, nifty_direction: str = "UNAVAILABLE") -> dict:
    detected_at = datetime.now(IST)
    base = {
        "Stock": name, "Symbol": symbol, "Signal Name": "—", "Signal": "NO SIGNAL",
        "Signal Time (IST)": "—", "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
        "Signal Age (min)": None, "Entry": None, "Stop Loss": None, "Exit / Target (1:2)": None,
        "Position Size (shares)": 0, "Planned Risk (₹)": 0.0, "Volume vs avg prior 5x": None,
        "LTP": None, "Today Open": None, "Reason": "No qualified completed 5-minute reversal pattern",
        "Pattern Candle (IST)": None, "Pattern OHLC": None, "Pattern Volume OK": None,
        "Pattern Volume vs prior 5x": None, "Completed 5m Candles": 0,
    }
    if not (time(9, 0) <= detected_at.time().replace(tzinfo=None) < time(16, 0)):
        base.update({"Signal": "OUTSIDE SESSION", "Reason": "NSE scanner window is 09:00–16:00 IST"})
        return base
    try:
        five_min = load_history(symbol, interval="5")
        if five_min is None or five_min.empty:
            base.update({"Signal": "NO DATA", "Reason": "Dhan returned no usable completed 5-minute candles"})
            return base
        previous_days = five_min[[ts.date() < detected_at.date() for ts in five_min.index]]
        if previous_days.empty:
            base.update({"Signal": "NO DATA", "Reason": "Previous trading-day close is unavailable"})
            return base
        previous_day = previous_days.index[-1].date()
        previous_day_close = float(previous_days[previous_days.index.date == previous_day]["Close"].iloc[-1])
        base["Previous Day Close"] = previous_day_close
        today_5m = five_min[[ts.date() == detected_at.date() for ts in five_min.index]].copy()
        base["Completed 5m Candles"] = len(today_5m)
        if today_5m.empty or today_5m.index[0].time().replace(tzinfo=None) != time(9, 15):
            base.update({"Signal": "FILTERED", "Reason": "The 09:15 NSE opening candle is missing"})
            return base
        base["Today Open"] = float(today_5m["Open"].iloc[0])
        base["LTP"] = round(float(today_5m["Close"].iloc[-1]), 2)
        if len(today_5m) < 6:
            base.update({"Signal": "NO DATA", "Reason": "Need five 5-minute context candles plus the reversal candle and its five-candle volume baseline"})
            return base
        recent = today_5m.iloc[-6:]
        if not has_consecutive_bars(recent.index, 5):
            base.update({"Signal": "FILTERED", "Reason": "The five context candles and reversal candle must be consecutive 5-minute bars"})
            return base
        pattern_bar = today_5m.iloc[-1]
        pattern_time = today_5m.index[-1]
        p3, p2, p1 = [today_5m.iloc[i] for i in (-4, -3, -2)]
        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            return base
        pattern, direction, stop, reason = setup
        if direction == "BUY" and nifty_direction != "BULLISH":
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} BUY rejected: NIFTY 50 must be BULLISH (live LTP above both today's open and previous trading-day close); current NIFTY direction is {nifty_direction}"})
            return base
        if direction == "SELL" and nifty_direction != "BEARISH":
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} SELL rejected: NIFTY 50 must be BEARISH (live LTP below both today's open and previous trading-day close); current NIFTY direction is {nifty_direction}"})
            return base
        base["Signal Name"] = pattern
        base["Pattern Candle (IST)"] = pattern_time.strftime("%d %b %Y %H:%M")
        base["Pattern OHLC"] = candle_ohlc_text(pattern_bar)
        prior_volumes = pd.to_numeric(today_5m["Volume"].iloc[-6:-1], errors="coerce")
        volume_ok, volume_ratio = confirm_breakout_volume(prior_volumes, pattern_bar.get("Volume"))
        base["Pattern Volume OK"] = volume_ok
        base["Pattern Volume vs prior 5x"] = round(volume_ratio, 2) if volume_ratio is not None else None
        base["Volume vs avg prior 5x"] = base["Pattern Volume vs prior 5x"]
        if not volume_ok:
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} rejected: 5-minute reversal-candle volume must be strictly above 1.5x the average of its five preceding completed candles"})
            return base
        entry = float(pattern_bar["Close"])
        stock_open = base["Today Open"]
        if not reversal_close_aligned(direction, entry, previous_day_close, stock_open) and direction == "BUY":
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} BUY rejected: reversal close must be above both previous trading-day close and today's open"})
            return base
        if not reversal_close_aligned(direction, entry, previous_day_close, stock_open) and direction == "SELL":
            base.update({"Signal": "FILTERED", "Reason": f"{pattern} SELL rejected: reversal close must be below both previous trading-day close and today's open"})
            return base
        if not valid_stop_for_direction(direction, entry, stop):
            base.update({"Signal": "INVALID SETUP", "Reason": "Pattern stop-loss is not on the correct side of the reversal-candle close"})
            return base
        risk = abs(entry - stop)
        if risk <= 0:
            base.update({"Signal": "INVALID SETUP", "Reason": "Reversal close and pattern stop-loss are equal"})
            return base
        qty = int(1000 // risk)
        if qty < 1:
            base.update({"Signal": "POSITION SIZE TOO SMALL", "Entry": round(entry, 2), "Stop Loss": round(stop, 2), "Reason": "One share would exceed the ₹1,000 per-trade planned-risk limit"})
            return base
        signal_end = pattern_time + pd.Timedelta("5min")
        base["Signal Time (IST)"] = signal_end.strftime("%d %b %Y %H:%M:%S")
        base["Signal Age (min)"] = round(max(0.0, (pd.Timestamp.now(tz=IST) - signal_end).total_seconds() / 60), 1)
        target = entry + 2 * risk if direction == "BUY" else entry - 2 * risk
        base.update({"Signal": direction, "Entry": round(entry, 2), "Stop Loss": round(stop, 2),
            "Exit / Target (1:2)": round(target, 2), "Position Size (shares)": qty,
            "Planned Risk (₹)": round(qty * risk, 2), "Reason": reason})
        return base
    except Exception as exc:
        base.update({"Signal": "NO DATA", "Reason": f"Dhan intraday data unavailable: {type(exc).__name__}: {str(exc)[:180]}"})
        return base


st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    .stApp { background: radial-gradient(ellipse at 50% -12%, #102b58 0%, #061329 42%, #020817 100%); }
    [data-testid="stHeader"] { background: rgba(2,8,23,.82); }
    .block-container { width:100%; max-width:1580px; padding:1rem clamp(.7rem,2.2vw,2rem) 1.2rem; }
    [data-testid="stVerticalBlock"] { gap:.58rem; }
    [data-testid="stHorizontalBlock"] { gap:.6rem; }

    /* Shared dashboard section headings */
    .panel-heading {
      display:flex; align-items:center; min-height:48px; box-sizing:border-box;
      color:#fff; font-size:clamp(1rem,1.8vw,1.22rem); font-weight:850;
      line-height:1.3; padding:.62rem .9rem; margin:1rem 0 .32rem;
      border:1px solid rgba(255,255,255,.3); border-radius:13px;
      box-shadow:0 4px 14px rgba(0,0,0,.2);
      overflow-wrap:anywhere;
    }
    .panel-blue { background:linear-gradient(100deg,#1b58c9,#09285f); border-color:#4b94ff; }
    .panel-purple { background:linear-gradient(100deg,#7131df,#351078); border-color:#b184ff; }
    .panel-gold { background:linear-gradient(100deg,#a76b08,#4a3007); border-color:#f0c238; }
    /* Trader mindset uses a distinct cool neon palette so it never blends with MCX gold panels. */
    .panel-teal { background:linear-gradient(105deg,#075e70,#12365b 72%,#172b55); border-color:#42d9d0; }
    .trader-mindset {
      box-sizing:border-box; width:100%; margin:.45rem 0 1rem; padding:clamp(16px,2.6vw,24px);
      border:1px solid rgba(66,217,208,.78); border-radius:18px;
      background:radial-gradient(ellipse at 92% 0%,rgba(65,111,190,.28),transparent 48%),linear-gradient(135deg,#102c45 0%,#111b35 58%,#172b49 100%);
      box-shadow:0 8px 24px rgba(0,0,0,.28),inset 0 1px 0 rgba(255,255,255,.08);
      color:#eafcff; overflow-wrap:anywhere; position:relative;
    }
    .trader-mindset .mindset-kicker { color:#55e4dc; font-size:.7rem; font-weight:900; letter-spacing:.18em; text-transform:uppercase; }
    .trader-mindset .mindset-title { margin:.45rem 0 .65rem; color:#9ff8e9; font-family:Georgia,'Times New Roman',serif; font-size:clamp(1.12rem,2.3vw,1.42rem); font-weight:800; letter-spacing:.025em; line-height:1.25; }
    .trader-mindset .mindset-message { color:#fff; font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif; font-size:clamp(1.04rem,2.2vw,1.32rem); font-weight:800; line-height:1.52; text-wrap:pretty; }
    .trader-mindset .mindset-practice { margin-top:.85rem; padding:.72rem .82rem; border:1px solid rgba(85,228,220,.22); border-left:3px solid #55e4dc; border-radius:10px; background:rgba(14,75,88,.28); color:#d8f5f3; font-size:.9rem; line-height:1.58; }
    .trader-mindset .mindset-practice b { color:#70eee3; letter-spacing:.045em; }
    .trader-mindset .mindset-date { margin-top:.7rem; color:#9bbbc9; font-size:.72rem; letter-spacing:.035em; }
    .panel-pink { background:linear-gradient(100deg,#aa198e,#4b0c60); border-color:#ed5bd5; }

    /* Consistent typography, descriptions and status/empty-state boxes */
    h2,h3,h4,[data-testid="stHeading"] h2,[data-testid="stHeading"] h3,[data-testid="stHeading"] h4 {
      color:#f8fbff !important; font-size:1.05rem !important; font-weight:800 !important;
      line-height:1.35 !important; margin:.9rem 0 .25rem !important;
    }
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"], p, li, label { color:#e4edff; }
    [data-testid="stMarkdownContainer"] p, p { font-size:.9rem; line-height:1.5; }
    [data-testid="stCaptionContainer"] { color:#bdcce4 !important; opacity:.94; }
    [data-testid="stCaptionContainer"] p { font-size:.82rem !important; line-height:1.45 !important; margin:.05rem 0 .3rem !important; }
    [data-testid="stAlert"] {
      background:linear-gradient(110deg,rgba(24,44,75,.96),rgba(10,25,48,.96)) !important;
      border:1px solid #526f9b !important; border-radius:14px !important;
      padding:.72rem .9rem !important; margin:.22rem 0 .5rem !important;
      color:#edf4ff !important; box-shadow:0 3px 12px rgba(0,0,0,.12);
    }
    [data-testid="stAlert"] p { color:#edf4ff !important; font-size:.9rem !important; line-height:1.55 !important; margin:0 !important; }
    hr { margin:.65rem 0 !important; border-color:rgba(160,180,215,.2) !important; }

    /* High-contrast signal cards: direction is immediately recognisable at a glance. */
    .signal-buy,.signal-sell,.signal-skip {
      box-sizing:border-box; width:100%; min-width:0; border-radius:15px; padding:14px 15px;
      margin:7px 0 11px; color:#f8fbff !important; font-size:.9rem;
      line-height:1.5; box-shadow:0 5px 16px rgba(0,0,0,.2);
      overflow-wrap:anywhere; word-break:normal;
    }
    .signal-buy { border:1.5px solid #28e58a !important; border-left:5px solid #28e58a !important; background:linear-gradient(112deg,rgba(0,91,57,.96),rgba(0,34,37,.97)) !important; }
    .signal-sell { border:1.5px solid #ff6878 !important; border-left:5px solid #ff6878 !important; background:linear-gradient(112deg,rgba(118,20,43,.96),rgba(45,9,31,.97)) !important; }
    .signal-skip { border:1.5px solid #f5b942 !important; border-left:5px solid #f5b942 !important; background:linear-gradient(112deg,rgba(105,66,8,.96),rgba(49,33,13,.97)) !important; }
    .signal-buy > div:first-child,.signal-sell > div:first-child,.signal-skip > div:first-child {
      display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:6px 12px;
      font-size:1rem !important; line-height:1.4 !important; margin-bottom:5px;
    }
    .signal-buy > div:first-child b:last-child,.signal-sell > div:first-child b:last-child,.signal-skip > div:first-child b:last-child {
      display:inline-flex; align-items:center; justify-content:center; min-width:54px;
      padding:3px 10px; border-radius:999px; font-size:.76rem; letter-spacing:.07em;
      background:rgba(0,0,0,.24); border:1px solid currentColor;
    }
    .signal-buy > div:first-child b:last-child { color:#7dffb8; }
    .signal-sell > div:first-child b:last-child { color:#ff9aa5; }
    .signal-skip > div:first-child b:last-child { color:#ffd477; }
    .signal-buy > div:not(:first-child),.signal-sell > div:not(:first-child),.signal-skip > div:not(:first-child) { line-height:1.55; }
    .signal-buy b,.signal-sell b,.signal-skip b { font-weight:800; }
    .signal-buy > div:nth-child(3),.signal-sell > div:nth-child(3),.signal-skip > div:nth-child(3) {
      margin:.35rem 0; color:#eaf3ff; font-weight:650;
    }
    /* Mobile: compact cards, comfortable tap-free reading, and no horizontal overflow. */
    @media (max-width: 640px) {
      .block-container { padding:.65rem .62rem 1rem !important; }
      [data-testid="stVerticalBlock"] { gap:.42rem; }
      [data-testid="stHorizontalBlock"] { gap:.42rem; }
      .panel-heading { min-height:43px; margin:.78rem 0 .28rem; padding:.55rem .72rem; border-radius:11px; font-size:1rem; }
      .signal-buy,.signal-sell,.signal-skip { padding:11px 11px 12px; margin:6px 0 9px; border-radius:12px; font-size:.84rem; line-height:1.48; }
      .signal-buy > div:first-child,.signal-sell > div:first-child,.signal-skip > div:first-child { font-size:.92rem !important; }
      .signal-buy > div:nth-child(2),.signal-sell > div:nth-child(2),.signal-skip > div:nth-child(2) { font-size:.76rem !important; }
      .signal-buy > div:nth-child(3),.signal-sell > div:nth-child(3),.signal-skip > div:nth-child(3) { font-size:.8rem !important; }
      .signal-buy > div:nth-child(4),.signal-sell > div:nth-child(4),.signal-skip > div:nth-child(4) {
        display:flex !important; flex-wrap:wrap !important; gap:5px 12px !important; font-size:.82rem !important;
      }
      .trader-mindset { padding:15px 14px; margin:.35rem 0 .8rem; border-radius:15px; }
      .trader-mindset .mindset-message { font-size:1.02rem; line-height:1.5; }
      [data-testid="stDataFrame"],[data-testid="stTable"] { max-width:100%; overflow-x:auto; }
    }
    @media (max-width: 380px) {
      .block-container { padding-left:.48rem !important; padding-right:.48rem !important; }
      .signal-buy,.signal-sell,.signal-skip { padding:10px 9px; }
      .signal-buy > div:first-child b:first-child,.signal-sell > div:first-child b:first-child,.signal-skip > div:first-child b:first-child { max-width:100%; }
    }
    .index-neutral {
      box-sizing:border-box; width:100%; border:1px solid #5e81b6;
      background:linear-gradient(110deg,#182c4e,#091a33); color:#f2f6ff;
      border-radius:14px; padding:12px; margin:5px 0;
    }

    /* Header, devotional message and index quote cards */
    .devotional-header { display:grid !important; grid-template-columns:minmax(92px,150px) minmax(0,1fr) minmax(92px,150px); align-items:center; gap:clamp(.4rem,2vw,1rem); width:100%; margin:.15rem 0 .7rem; padding:.2rem .25rem .65rem; border-bottom:1px solid rgba(243,195,91,.4); text-align:center; }
    .devotional-header > div { min-width:0; margin:0 auto; text-align:center; }
    .devotional-header img { display:block; width:100%; height:clamp(88px,12vw,150px); object-fit:contain; }
    .devotional-header .brand-title { display:block; width:100%; margin:0 auto; color:#fff !important; -webkit-text-fill-color:#fff !important; background:none !important; font-size:clamp(1.3rem,3vw,2.25rem) !important; font-weight:900 !important; line-height:1.16 !important; text-align:center; }
    .brand-subtitle { color:#ffe11a; font-size:clamp(1rem,2.2vw,1.55rem); font-weight:900; text-align:center; margin:.12rem 0; }
    .brand-tagline { color:#edf4ff; font-size:clamp(.7rem,1.5vw,1rem); line-height:1.4; text-align:center; }
    .brand-divider { width:min(72%,360px); height:2px; margin:.48rem auto; background:linear-gradient(90deg,transparent,#f2c45d,#fff0ad,#f2c45d,transparent); }
    .god-blessing-top { margin:8px 0 12px; padding:12px 14px; text-align:center; border:1px solid rgba(244,190,75,.65); border-radius:14px; background:linear-gradient(100deg,rgba(66,38,10,.55),rgba(25,26,58,.7),rgba(66,38,10,.55)); color:#f5eddf; font-size:.92rem; font-weight:750; line-height:1.55; }
    [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(0,67,51,.92),rgba(0,25,27,.96)) !important; border:1.5px solid #17cf78 !important; border-radius:15px !important; padding:11px 12px !important; box-shadow:0 4px 14px rgba(0,0,0,.16); }
    [data-testid="stMetricLabel"] { color:#d9f8ed !important; font-size:.78rem !important; font-weight:800 !important; }
    [data-testid="stMetricValue"] { color:#fff !important; font-size:clamp(1.05rem,2vw,1.65rem) !important; font-weight:850 !important; }
    [data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid #4b83d7 !important; border-radius:12px !important; overflow:hidden !important; }
    .index-direction-grid { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:.65rem; align-items:stretch; }
    .index-direction-card { min-width:0; min-height:112px; display:flex; flex-direction:column; justify-content:center; text-align:center; border-radius:14px !important; padding:.8rem; overflow-wrap:anywhere; }
    .index-direction-name { font-size:.82rem; font-weight:850; }
    .index-direction-value { font-size:1rem; margin:4px 0; font-weight:800; }
    .index-direction-details { font-size:.72rem; line-height:1.45; font-weight:500; }

    .stButton > button { border-radius:11px; font-weight:750; }
    @media(max-width:768px) {
      .block-container { padding:.48rem .55rem .85rem !important; }
      .panel-heading { min-height:44px; font-size:.98rem !important; padding:.52rem .65rem !important; margin-top:.85rem !important; }
      .devotional-header { grid-template-columns:56px minmax(0,1fr) 56px; gap:.3rem; padding-left:0; padding-right:0; }
      .devotional-header img { height:70px; }
      .brand-title { font-size:clamp(1.05rem,4.8vw,1.45rem) !important; line-height:1.2 !important; }
      .brand-subtitle { font-size:.98rem; }
      .brand-tagline { font-size:.7rem; }
      [data-testid="stMetric"] { padding:8px 7px !important; border-radius:12px !important; }
      [data-testid="stMetricLabel"] { font-size:.68rem !important; }
      [data-testid="stMetricValue"] { font-size:1rem !important; }
      .index-direction-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:.5rem; }
      .index-direction-card { min-height:102px; padding:.62rem; }
      .index-direction-name { font-size:.76rem; }
      .index-direction-value { font-size:.92rem; }
      .index-direction-details { font-size:.66rem; }
      .signal-buy,.signal-sell { padding:10px 11px; margin:6px 0 9px; }
      .signal-buy > div:first-child,.signal-sell > div:first-child { font-size:.88rem !important; }
      [data-testid="stAlert"] { padding:.62rem .72rem !important; }
      [data-testid="stAlert"] p { font-size:.86rem !important; }
      [data-testid="stCaptionContainer"] p { font-size:.78rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="devotional-header">
      <div><img src="https://raw.githubusercontent.com/sureshr89/Stocks-Monthly-Gainers-and-Losers-/main/ganesha.webp" alt="Lord Ganesha"></div>
      <div><h1 class="brand-title">📈 STOCKS – MONTHLY<br>GAINERS AND LOSERS</h1><div class="brand-subtitle">Market Pulse Dashboard</div><div class="brand-tagline">NSE · Index Signals · Index Options<br>MCX Futures · MCX Options</div><div class="brand-divider"></div></div>
      <div><img src="https://raw.githubusercontent.com/sureshr89/Stocks-Monthly-Gainers-and-Losers-/main/lakshmi.webp" alt="Goddess Lakshmi"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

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
st.caption("LIVE MARKET DATA  ·  NSE + MCX  ·  60-SECOND DATA REFRESH")

st_autorefresh(interval=60_000, key="nifty50_reversal_refresh")
now = datetime.now(IST)
components.html(
    f"""
    <div style="text-align:center;padding:7px 12px;margin:2px 0 10px;color:#bdcce4;font:600 12px Inter,Arial,sans-serif">
      WEBSITE LAST UPDATED · <span id="website-updated-time">Loading…</span>
    </div>
    <script>
    (() => {{
      const node = document.getElementById("website-updated-time");
      const updatedAt = new Date({int(now.timestamp() * 1000)});
      if (node) node.textContent = updatedAt.toLocaleString(undefined, {{ dateStyle: "medium", timeStyle: "medium" }});
    }})();
    </script>
    """,
    height=32,
)

try:
    get_dhan_client()
except Exception as exc:
    st.error(f"Dhan connection is not ready: {exc}")
    st.info("Add DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN to Streamlit Secrets, then restart the app. Never share the token in chat or commit it to GitHub.")
    st.stop()

nse_session_active = time(9, 0) <= now.time().replace(tzinfo=None) < time(16, 0)
# User-requested MCX signal window: 17:00–21:00 IST.
mcx_session_active = time(17, 0) <= now.time().replace(tzinfo=None) < time(21, 0)

@st.cache_data(ttl=60, show_spinner=False)
def load_all_index_quotes():
    return get_all_index_quotes()


st.markdown('<div class="panel-heading panel-blue">📊 &nbsp; LIVE INDEX DIRECTION</div>', unsafe_allow_html=True)
st.caption("Live LTP versus previous close and today’s open · BULLISH only above both · BEARISH only below both")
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
        # Fail closed: never display a directional label unless both reference
        # prices are present in the same quote payload.
        required_quote_fields = ("ltp", "open", "previous_close", "open_change_points", "open_change_pct")
        if direction in ("BULLISH", "BEARISH") and not all(
            quote.get(field) is not None for field in required_quote_fields
        ):
            direction = "UNAVAILABLE"
            quote = {**quote, "reason": "Dhan quote is missing previous close or today's open; direction cannot be verified"}
        card_class = "signal-buy" if direction == "BULLISH" else "signal-sell" if direction == "BEARISH" else "index-neutral"
        if direction in ("BULLISH", "BEARISH"):
            details = (
                f'LTP {quote["ltp"]:,.2f}<br>'
                f'Previous Close {quote["previous_close"]:,.2f}<br>'
                f'Today Open {quote["open"]:,.2f}<br>'
                f'vs open {quote["open_change_points"]:+,.2f} pts ({quote["open_change_pct"]:+.2f}%)'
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
st.markdown('<div class="panel-heading panel-blue">📈 &nbsp; NSE SPOT INDEX SIGNALS</div>', unsafe_allow_html=True)
st.caption("BANK NIFTY · SENSEX · FINNIFTY · MIDCPNIFTY · NIFTY 50 is analysed in the advanced OI/volume panel below")
st.caption("Legacy reversal-pattern signals for the other indices only. NIFTY 50 candlestick signal generation has been replaced by the multi-factor engine below.")
index_rows = [scan_index(name, index_quotes.get(name, {}).get("direction", "UNAVAILABLE")) for name in INDEX_NAMES if name != "NIFTY 50"]
if "retained_index_signals" not in st.session_state:
    st.session_state.retained_index_signals = {}
if "stopped_index_signal_keys" not in st.session_state:
    st.session_state.stopped_index_signal_keys = set()
for candidate in index_rows:
    quote = index_quotes.get(candidate["Index"], {})
    candidate["Today Open"] = quote.get("open", candidate.get("Today Open"))
    candidate["LTP"] = quote.get("ltp", candidate.get("LTP"))
    old = st.session_state.retained_index_signals.get(candidate["Index"])
    if old:
        old.update({"Today Open": candidate["Today Open"], "LTP": candidate["LTP"]})
    if candidate["Signal"] in ("BUY", "SELL") and not signal_has_expired(candidate, "Latest Completed Candle (IST)"):
        signal_key = (candidate["Index"], candidate["Signal"], candidate.get("Latest Completed Candle (IST)"))
        if signal_key not in st.session_state.stopped_index_signal_keys and old is None:
            st.session_state.retained_index_signals[candidate["Index"]] = candidate
# Remove a spot-index signal immediately when the live spot quote reaches its SL.
for index_name, signal in list(st.session_state.retained_index_signals.items()):
    status = classify_trade_status(signal.get("Signal"), signal.get("LTP"), signal.get("Entry"), signal.get("Stop Loss"), signal.get("Target"))
    if signal_has_expired(signal, "Latest Completed Candle (IST)") or status in ("STOP-LOSS HIT", "TARGET REACHED"):
        if status == "STOP-LOSS HIT":
            st.session_state.stopped_index_signal_keys.add((index_name, signal.get("Signal"), signal.get("Latest Completed Candle (IST)")))
        st.session_state.retained_index_signals.pop(index_name, None)
    else:
        stamp = pd.to_datetime(signal.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce")
        if not pd.isna(stamp):
            signal["Signal Age (min)"] = round(max(0.0, (pd.Timestamp.now(tz=IST).tz_localize(None) - stamp).total_seconds() / 60), 1)
index_signals = sorted(st.session_state.retained_index_signals.values(), key=lambda item: pd.to_datetime(item.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)
if index_signals:
    st.caption(f"Showing {min(len(index_signals), 6)} latest index reversal signals")
    for rank, signal in enumerate(index_signals[:6], start=1):
        status = classify_trade_status(
            signal["Signal"], signal.get("LTP"), signal.get("Entry"),
            signal.get("Stop Loss"), signal.get("Target")
        )
        css_class = "signal-buy" if status == "ENTRY ACTIVE" else "signal-skip" if status in ("ENTRY NOT REACHED", "QUOTE UNAVAILABLE") else "signal-sell" if status == "STOP-LOSS HIT" else "index-neutral"
        op, px = signal.get("Today Open"), signal.get("LTP")
        move = (px - op) if op is not None and px is not None else None
        move_line = f'Today open: {move:+,.2f} pts ({move / op * 100:+.2f}%)' if move is not None and op else 'Today open movement unavailable'
        ltp_line = f'Live LTP {px:,.2f}' if px is not None else 'Live LTP unavailable'
        st.markdown(
            f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Index"]} SPOT</b><b>{status}</b></div>'
            f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Signal"]} · {signal["Pattern"]} · 5m · {signal["Signal Age (min)"]:.1f} min old</div>'
            f'<div style="font-size:11px;font-weight:700">{move_line} · {ltp_line}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY {signal["Entry"]:,.2f}</b><b>SL {signal["Stop Loss"]:,.2f}</b><b>TARGET {signal["Target"]:,.2f}</b></div>'
            f'<div style="font-size:11px;margin-top:4px">SPOT INDEX LEVELS · VOLUME NOT AVAILABLE · Completed {signal["Latest Completed Candle (IST)"]} IST · Status uses dashboard live quote</div></div>',
            unsafe_allow_html=True,
        )
else:
    st.info("No qualified index signals right now. A valid completed 5-minute reversal pattern and alignment with that index's own LTP versus today's open are required.")
    rejected = [f'{row["Index"]}: {row["Reason"]}' for row in index_rows if row["Signal"] not in ("NO SIGNAL", "OUTSIDE SESSION")]
    if rejected:
        st.caption(" · ".join(rejected[:3]))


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


@st.cache_data(ttl=75, show_spinner=False)
def load_mcx_history(security_id: str):
    return completed_mcx_candles(get_mcx_history(security_id, interval="5", days=5))


@st.cache_data(ttl=300, show_spinner=False)
def load_mcx_option_expiries(underlying_security_id: str):
    return get_mcx_option_expiries(underlying_security_id)


@st.cache_data(ttl=60, show_spinner=False)
def load_mcx_option_chain(underlying_security_id: str, expiry: str):
    return get_mcx_option_chain(underlying_security_id, expiry)


@st.cache_data(ttl=60, show_spinner=False)
def load_mcx_option_metadata(security_id: str):
    return get_mcx_option_metadata(security_id)


@st.cache_data(ttl=75, show_spinner=False)
def load_mcx_option_history(security_id: str):
    return completed_mcx_candles(get_mcx_option_history(security_id, interval="5", days=2))


@st.cache_data(ttl=45, show_spinner=False)
def scan_mcx_option_suggestion(spot_signal: dict) -> dict:
    """Use MCX futures signal for direction and option candles for trade levels."""
    result = {
        "Underlying": spot_signal.get("Instrument"), "Spot Contract": spot_signal.get("Contract"),
        "Spot Signal": spot_signal.get("Signal"), "Status": "NOT AVAILABLE",
        "Option Type": "CE" if spot_signal.get("Signal") == "BUY" else "PE",
        "Expiry": None, "Option Contract": None, "Security ID": None, "Strike": None,
        "Entry": None, "Stop Loss": None, "Target": None, "Target 1": None, "Target 2": None, "Target 3": None, "Lot Size": None,
        "Lots": 0, "Quantity": 0, "Planned Risk (₹)": None, "Premium Outlay (₹)": None,
        "Delta": None, "Theta": None, "IV": None, "Volume": None, "OI": None,
        "Spread %": None, "Signal Time (IST)": spot_signal.get("Latest Completed Candle (IST)"),
        "Reason": "Waiting for a qualified MCX underlying signal",
    }
    if spot_signal.get("Signal") not in ("BUY", "SELL"):
        return result
    try:
        expiries = load_mcx_option_expiries(str(spot_signal["Security ID"]))
        today = datetime.now(IST).date()
        expiry = select_next_mcx_option_expiry(expiries, today)
        if expiry is None:
            result.update({"Status": "REJECTED", "Reason": "No listed MCX option expiry remains after today"})
            return result
        chain = load_mcx_option_chain(str(spot_signal["Security ID"]), expiry)
        selection = select_mcx_option_contract(chain, spot_signal["Signal"])
        if selection is None:
            result.update({"Status": "REJECTED", "Expiry": expiry, "Reason": "No ATM/ITM option passed liquidity, spread, Delta and Theta filters"})
            return result
        metadata = load_mcx_option_metadata(selection["security_id"])
        option_candles = load_mcx_option_history(selection["security_id"])
        if option_candles is None or option_candles.empty:
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "No completed 5-minute candles returned for selected MCX option"})
            return result
        signal_end = pd.to_datetime(spot_signal["Latest Completed Candle (IST)"])
        signal_end = signal_end.tz_localize(IST) if signal_end.tzinfo is None else signal_end.tz_convert(IST)
        eligible_candles = option_candles[(option_candles.index + pd.Timedelta(minutes=5)) <= signal_end]
        if eligible_candles.empty:
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "No completed option candle exists at or before spot signal completion"})
            return result
        latest_end = eligible_candles.index[-1] + pd.Timedelta(minutes=5)
        if latest_end < signal_end - pd.Timedelta(minutes=10):
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "Option candle data is more than 10 minutes stale at spot signal time"})
            return result
        recent = eligible_candles.tail(3)
        entry = float(eligible_candles["Close"].iloc[-1])
        stop = float(recent["Low"].min())
        if not valid_stop_for_direction("BUY", entry, stop):
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "Last three option candles do not provide a valid structural low below entry"})
            return result
        lot_size = int(metadata.get("Lot Size") or 0)
        risk_per_unit = entry - stop
        target = entry + 2 * risk_per_unit
        common = {
            "Expiry": expiry, "Option Contract": metadata.get("Contract"),
            "Security ID": selection["security_id"], "Strike": selection["strike"],
            "Entry": round(entry, 2), "Stop Loss": round(stop, 2),
            "Target": round(target, 2), "Lot Size": lot_size or None,
            "Delta": round(selection["delta"], 3), "Theta": round(selection["theta"], 3),
            "IV": round(selection["iv"], 2), "Volume": selection["volume"],
            "OI": selection["oi"], "Spread %": round(selection["spread_pct"], 2),
        }
        if lot_size <= 0:
            result.update(common)
            result.update({
                "Status": "SIGNAL — LOT SIZE UNAVAILABLE",
                "Reason": "Qualified CE/PE setup; Dhan instrument metadata did not provide a valid lot size, so quantity and planned risk cannot be calculated.",
            })
            return result
        lots_2k, quantity_2k, one_lot_risk = calculate_option_position_size(entry, stop, lot_size, 2000)
        lots_5k, quantity_5k, _ = calculate_option_position_size(entry, stop, lot_size, 5000)
        if lots_2k >= 1:
            lots, quantity = lots_2k, quantity_2k
            status = "READY — WITHIN ₹2,000"
            planned_risk = risk_per_unit * quantity
            sizing_note = "Primary size fits the ₹2,000 planned-risk limit."
        elif lots_5k >= 1:
            lots, quantity = lots_5k, quantity_5k
            status = "ALTERNATIVE — UP TO ₹5,000"
            planned_risk = risk_per_unit * quantity
            sizing_note = f"One lot exceeds ₹2,000 (₹{one_lot_risk:,.2f}); showing the whole-lot alternative within ₹5,000."
        else:
            lots, quantity, planned_risk = 0, 0, 0.0
            status = "SIGNAL — NO SIZE ≤₹5,000"
            sizing_note = f"Signal and levels are valid, but one lot risks ₹{one_lot_risk:,.2f}; no whole-lot size fits within ₹5,000."
        result.update(common)
        result.update({
            "Status": status, "Lots": lots, "Quantity": quantity,
            "Planned Risk (₹)": round(planned_risk, 2),
            "One Lot Risk (₹)": round(one_lot_risk, 2),
            "Premium Outlay (₹)": round(entry * quantity, 2) if quantity else None,
            "Alternative Lots (≤₹5,000)": lots_5k if lots_2k < 1 else 0,
            "Alternative Quantity (≤₹5,000)": quantity_5k if lots_2k < 1 else 0,
            "Reason": "Spot signal sets CE/PE direction; option candles up to signal time set entry, structural SL and unchanged 1:2 target. " + sizing_note,
        })
        return result
    except Exception:
        # Keep provider diagnostics out of the public dashboard; transient 5xx
        # responses often contain raw HTML and are not useful to end users.
        result.update({
            "Status": "TEMPORARILY UNAVAILABLE",
            "Reason": "MCX option data is temporarily unavailable from Dhan. Please retry shortly. The underlying signal is not an option-entry confirmation.",
        })
        return result



@st.cache_data(ttl=300, show_spinner=False)
def load_index_option_expiries(index_name: str):
    return get_index_option_expiries(index_name)


@st.cache_data(ttl=60, show_spinner=False)
def load_index_option_chain(index_name: str, expiry: str):
    return get_index_option_chain(index_name, expiry)


@st.cache_data(ttl=60, show_spinner=False)
def load_index_option_metadata(index_name: str, security_id: str, expiry: str, strike: float, option_type: str):
    return get_index_option_metadata(index_name, security_id, expiry, strike, option_type)


@st.cache_data(ttl=75, show_spinner=False)
def load_index_option_history(index_name: str, security_id: str):
    return completed_mcx_candles(get_index_option_history(index_name, security_id, interval="5", days=2))


@st.cache_data(ttl=45, show_spinner=False)
def scan_index_option_suggestion(spot_signal: dict) -> dict:
    """Mirror MCX option suggestions for a qualified NSE/BSE spot-index reversal."""
    index_name = spot_signal.get("Index")
    direction = spot_signal.get("Signal")
    result = {
        "Underlying": index_name, "Spot Signal": direction, "Status": "NOT AVAILABLE",
        "Option Type": "CE" if direction == "BUY" else "PE",
        "Expiry": None, "Option Contract": None, "Security ID": None, "Strike": None,
        "Entry": None, "Stop Loss": None, "Target": None, "Target 1": None, "Target 2": None, "Target 3": None, "Lot Size": None,
        "Lots": 0, "Quantity": 0, "Planned Risk (₹)": None, "Premium Outlay (₹)": None,
        "Delta": None, "Theta": None, "IV": None, "Volume": None, "OI": None,
        "Spread %": None, "Signal Time (IST)": spot_signal.get("Latest Completed Candle (IST)"),
        "Reason": "Waiting for a qualified index spot signal",
    }
    if index_name not in INDEX_NAMES or direction not in ("BUY", "SELL"):
        return result
    try:
        expiries = load_index_option_expiries(index_name)
        expiry = select_next_mcx_option_expiry(expiries, datetime.now(IST).date(), min_days=1 if index_name == "NIFTY 50" else 7)
        if expiry is None:
            result.update({"Status": "REJECTED", "Reason": "No listed index-option expiry has at least 7 calendar days remaining"})
            return result
        chain = load_index_option_chain(index_name, expiry)
        selection = select_mcx_option_contract(chain, direction)
        if selection is None:
            result.update({"Status": "REJECTED", "Expiry": expiry, "Reason": "No ATM/ITM CE/PE passed liquidity, spread, Delta and Theta filters"})
            return result
        metadata = load_index_option_metadata(
            index_name, selection["security_id"], expiry, selection["strike"], selection["option_type"]
        )
        option_candles = load_index_option_history(index_name, selection["security_id"])
        if option_candles is None or option_candles.empty:
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "No completed 5-minute candles returned for selected index option"})
            return result
        signal_end = pd.to_datetime(spot_signal["Latest Completed Candle (IST)"])
        signal_end = signal_end.tz_localize(IST) if signal_end.tzinfo is None else signal_end.tz_convert(IST)
        eligible_candles = option_candles[(option_candles.index + pd.Timedelta(minutes=5)) <= signal_end]
        if eligible_candles.empty:
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "No completed option candle exists at or before index signal completion"})
            return result
        latest_end = eligible_candles.index[-1] + pd.Timedelta(minutes=5)
        if latest_end < signal_end - pd.Timedelta(minutes=10):
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "Index-option candle data is more than 10 minutes stale at spot signal time"})
            return result
        recent = eligible_candles.tail(3)
        entry = float(eligible_candles["Close"].iloc[-1])
        stop = float(recent["Low"].min())
        tick = float(metadata["Tick Size"])
        entry = round(round(entry / tick) * tick, 2)
        stop = round(round(stop / tick) * tick, 2)
        if not valid_stop_for_direction("BUY", entry, stop):
            result.update({"Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"], "Reason": "Last three option candles do not provide a valid structural low below premium entry"})
            return result
        lot_size = int(metadata["Lot Size"])
        risk = entry - stop
        target_1 = round(round((entry + risk) / tick) * tick, 2)
        target_2 = round(round((entry + 1.5 * risk) / tick) * tick, 2)
        target_3 = round(round((entry + 2 * risk) / tick) * tick, 2)
        lots, quantity, one_lot_risk = calculate_option_position_size(entry, stop, lot_size, 2000)
        if lots < 1:
            result.update({
                "Status": "REJECTED", "Expiry": expiry, "Option Contract": metadata["Contract"],
                "Entry": entry, "Stop Loss": stop, "Target": target_3,
                "Target 1": target_1, "Target 2": target_2, "Target 3": target_3,
                "Lot Size": lot_size, "Planned Risk (₹)": round(one_lot_risk or 0, 2),
                "Reason": f"One lot risks ₹{one_lot_risk:,.2f}, above the ₹2,000 planned-risk limit",
            })
            return result
        result.update({
            "Status": "READY", "Expiry": expiry, "Option Contract": metadata["Contract"],
            "Security ID": selection["security_id"], "Strike": selection["strike"],
            "Entry": entry, "Stop Loss": stop, "Target": target_3,
            "Target 1": target_1, "Target 2": target_2, "Target 3": target_3,
            "Lot Size": lot_size, "Lots": lots, "Quantity": quantity,
            "Planned Risk (₹)": round(risk * quantity, 2), "Premium Outlay (₹)": round(entry * quantity, 2),
            "Delta": round(selection["delta"], 3), "Theta": round(selection["theta"], 3),
            "IV": round(selection["iv"], 2), "Volume": selection["volume"],
            "OI": selection["oi"], "Spread %": round(selection["spread_pct"], 2),
            "Reason": "Index reversal sets CE/PE direction; completed option candles set premium entry, structural SL and 1:2 target",
        })
        return result
    except Exception:
        result.update({
            "Status": "TEMPORARILY UNAVAILABLE",
            "Reason": "Index option data is temporarily unavailable from Dhan. Please retry shortly. The underlying signal is not an option-entry confirmation.",
        })
        return result




st.markdown('<div class="panel-heading panel-blue">🧠 &nbsp; NIFTY 50 OI + VOLUME DIRECTION ENGINE</div>', unsafe_allow_html=True)
st.caption("NIFTY spot structure + front-month futures OI/volume + timestamped CE/PE OI and volume changes + futures VWAP. Spot-index volume is never used.")
nifty_signal = scan_nifty_direction(index_quotes.get("NIFTY 50", {}))
score_cols = st.columns(4)
score_cols[0].metric("Decision", nifty_signal.get("Signal", "NO TRADE"))
score_cols[1].metric("Bullish score", f'{nifty_signal.get("Bullish Score", 0)}/100')
score_cols[2].metric("Bearish score", f'{nifty_signal.get("Bearish Score", 0)}/100')
score_cols[3].metric("Signal age", f'{nifty_signal.get("Signal Age (min)") if nifty_signal.get("Signal Age (min)") is not None else "—"} min')
st.write(nifty_signal.get("Reason", ""))
nifty_option = None
if nifty_signal.get("Signal") in ("BUY", "SELL"):
    nifty_option = scan_index_option_suggestion(nifty_signal)
    if nifty_option.get("Entry") is not None and nifty_option.get("Stop Loss") is not None:
        st.markdown(
            f'<div class="signal-buy"><b>BUY {nifty_option.get("Option Contract") or nifty_option.get("Option Type")} · {nifty_option.get("Status")}</b>'
            f'<div style="font-size:12px;margin:5px 0">Expiry {nifty_option.get("Expiry")} · Future {nifty_signal.get("Future Contract")} · Signal {nifty_signal.get("Latest Completed Candle (IST)")} IST</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY ₹{nifty_option["Entry"]:,.2f}</b><b>SL ₹{nifty_option["Stop Loss"]:,.2f}</b>'
            f'<b>T1 ₹{nifty_option.get("Target 1", 0):,.2f}</b><b>T2 ₹{nifty_option.get("Target 2", 0):,.2f}</b><b>T3 ₹{nifty_option.get("Target 3", 0):,.2f}</b></div>'
            f'<div style="font-size:12px;margin-top:5px">Strike {nifty_option.get("Strike")} · Delta {nifty_option.get("Delta")} · IV {nifty_option.get("IV")}% · OI {nifty_option.get("OI")} · Volume {nifty_option.get("Volume")} · Spread {nifty_option.get("Spread %")}%</div>'
            f'<div style="font-size:12px;margin-top:4px">Lots {nifty_option.get("Lots")} · Quantity {nifty_option.get("Quantity")} · Planned risk ₹{nifty_option.get("Planned Risk (₹)") or 0:,.0f} · Premium outlay ₹{nifty_option.get("Premium Outlay (₹)") or 0:,.0f}</div>'
            f'<div style="font-size:11px;margin-top:4px">{nifty_option.get("Reason", "")}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(f'NIFTY direction detected, but no tradeable CE/PE contract: {nifty_option.get("Status")} · {nifty_option.get("Reason")}')
else:
    st.info("NO TRADE: the engine waits for verified futures OI and at least two comparable option-chain snapshots, then requires a strong directional score and score separation.")
# Capture the three requested daily decision checkpoints in this active app session.
today_key = now.date().isoformat()
if st.session_state.get("nifty_checkpoint_date") != today_key:
    st.session_state["nifty_checkpoint_date"] = today_key
    st.session_state["nifty_checkpoint_reports"] = {}
checkpoint_minutes = {"09:25": 9 * 60 + 25, "10:00": 10 * 60, "13:30": 13 * 60 + 30}
current_minute = now.hour * 60 + now.minute
for checkpoint, checkpoint_minute in checkpoint_minutes.items():
    if checkpoint_minute <= current_minute < checkpoint_minute + 2:
        option = nifty_option or {}
        st.session_state["nifty_checkpoint_reports"][checkpoint] = {
            "Checkpoint": checkpoint,
            "Captured (IST)": now.strftime("%H:%M:%S"),
            "Decision": nifty_signal.get("Signal", "NO TRADE"),
            "Bullish": nifty_signal.get("Bullish Score", 0),
            "Bearish": nifty_signal.get("Bearish Score", 0),
            "Option": option.get("Option Contract") or "—",
            "Expiry": option.get("Expiry") or nifty_signal.get("Option Chain Expiry") or "—",
            "Entry": option.get("Entry"),
            "SL": option.get("Stop Loss"),
            "T1": option.get("Target 1"),
            "T2": option.get("Target 2"),
            "T3": option.get("Target 3"),
            "Status": option.get("Status") or nifty_signal.get("Option Flow", "NO TRADE"),
        }
st.markdown("**Today's NIFTY checkpoints**")
checkpoint_rows = [
    st.session_state.get("nifty_checkpoint_reports", {}).get(key, {"Checkpoint": key, "Decision": "Awaiting checkpoint"})
    for key in checkpoint_minutes
]
st.dataframe(pd.DataFrame(checkpoint_rows), use_container_width=True, hide_index=True)
st.caption("Checkpoint snapshots are stored in this running Streamlit session; a restart clears today's on-page history.")

with st.expander("NIFTY model diagnostics", expanded=False):
    st.json(nifty_signal.get("Components", {}))
    st.caption(f'Front future: {nifty_signal.get("Future Contract", "—")} · Futures expiry: {nifty_signal.get("Future Expiry", "—")} · Option-chain expiry: {nifty_signal.get("Option Chain Expiry", "—")}')
    st.caption("Decision checkpoints: 09:25, 10:00 and 13:30 IST. The dashboard refreshes every 60 seconds and recalculates from fresh completed candles/snapshots.")

@st.cache_data(ttl=45, show_spinner=False)
def scan_mcx_contract(contract: dict) -> dict:
    now = datetime.now(IST)
    result = {"Instrument": contract["Instrument"], "Contract": contract["Contract"], "Security ID": str(contract["Security ID"]), "Expiry": str(contract["Expiry"]),
        "Signal": "NO SIGNAL", "Pattern": "—", "Timeframe": "15m reversal only", "Entry": None, "Stop Loss": None,
        "Target": None, "Signal Age (min)": None, "Volume vs avg prior 5x": None, "Feed Status": "NO DATA",
        "Lot Size": int(contract.get("Lot Size") or 0), "Lots": 0, "Quantity": 0, "Planned Risk (₹)": 0.0,
        "Latest Completed Candle (IST)": None, "Reason": "No qualified completed 15-minute reversal pattern",
        "Pattern Volume OK": None, "Pattern Volume vs prior 5x": None,
        "Pattern Candle (IST)": None, "Pattern OHLC": None, "Today Open": None, "LTP": None,
        "Completed 5m Candles": 0, "Completed 15m Candles": 0}
    try:
        five_min = load_mcx_history(str(contract["Security ID"]))
        if five_min is None or five_min.empty:
            result.update({"Signal": "NO DATA", "Feed Status": "NO DATA", "Reason": "Dhan returned no usable completed 5-minute candles"})
            return result
        result["Feed Status"] = "CONNECTED"
        previous_days = five_min[[ts.date() < now.date() for ts in five_min.index]]
        if previous_days.empty:
            result.update({"Signal": "NO DATA", "Feed Status": "NO DATA", "Reason": "Previous trading-day MCX close is unavailable"})
            return result
        previous_day = previous_days.index[-1].date()
        previous_day_close = float(previous_days[previous_days.index.date == previous_day]["Close"].iloc[-1])
        result["Previous Day Close"] = previous_day_close
        today_5m = five_min[[ts.date() == now.date() for ts in five_min.index]].copy()
        result["Completed 5m Candles"] = len(today_5m)
        if today_5m.empty or today_5m.index[0].time().replace(tzinfo=None) != time(9, 0):
            result.update({"Signal": "FILTERED", "Reason": "MCX 09:00 opening candle unavailable; daily-open alignment cannot be verified"})
            return result
        commodity_open = float(today_5m["Open"].iloc[0])
        result["Today Open"] = commodity_open
        result["LTP"] = float(today_5m["Close"].iloc[-1])
        result["Latest Completed Candle (IST)"] = (five_min.index[-1] + pd.Timedelta("5min")).strftime("%d %b %Y %H:%M")
        fifteen_min = aggregate_completed_15m_candles(today_5m)
        result["Completed 15m Candles"] = len(fifteen_min)
        if len(fifteen_min) < 6:
            result.update({"Signal": "NO DATA", "Reason": f"Only {len(fifteen_min)} complete 15-minute candles are available; six are required"})
            return result
        recent = fifteen_min.iloc[-6:]
        if any(ts.date() != now.date() for ts in recent.index) or not has_consecutive_bars(recent.index, 15):
            result.update({"Signal": "FILTERED", "Reason": "The latest six 15-minute setup/volume candles must be consecutive and belong to today's MCX session"})
            return result
        pattern_start = fifteen_min.index[-1]
        pattern_end = pattern_start + pd.Timedelta("15min")
        pattern_bar = fifteen_min.iloc[-1]
        p3, p2, p1 = [fifteen_min.iloc[i] for i in (-4, -3, -2)]
        result["Pattern Candle (IST)"] = pattern_start.strftime("%d %b %Y %H:%M")
        result["Pattern OHLC"] = candle_ohlc_text(pattern_bar)
        result["Signal Age (min)"] = round(max(0.0, (pd.Timestamp.now(tz=IST) - pattern_end).total_seconds() / 60), 1)
        setup = detect_mcx_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            return result
        pattern, direction, stop, reason = setup
        result["Pattern"] = pattern
        prior_volumes = pd.to_numeric(fifteen_min["Volume"].iloc[-6:-1], errors="coerce")
        volume_ok, volume_ratio = confirm_breakout_volume(prior_volumes, pattern_bar["Volume"])
        result["Pattern Volume OK"] = volume_ok
        result["Pattern Volume vs prior 5x"] = round(volume_ratio, 2) if volume_ratio is not None else None
        result["Volume vs avg prior 5x"] = result["Pattern Volume vs prior 5x"]
        if not volume_ok:
            result.update({"Signal": "FILTERED", "Reason": f"15-minute {pattern} rejected: reversal-candle volume must be strictly above 1.5x the average of its five preceding completed 15-minute candles"})
            return result
        entry = float(pattern_bar["Close"])
        if not reversal_close_aligned(direction, entry, previous_day_close, commodity_open) and direction == "BUY":
            result.update({"Signal": "FILTERED", "Reason": "BUY requires the completed 15-minute reversal close to be above both previous trading-day close and today's MCX open"})
            return result
        if not reversal_close_aligned(direction, entry, previous_day_close, commodity_open) and direction == "SELL":
            result.update({"Signal": "FILTERED", "Reason": "SELL requires the completed 15-minute reversal close to be below both previous trading-day close and today's MCX open"})
            return result
        if not valid_stop_for_direction(direction, entry, stop):
            result.update({"Signal": "INVALID SETUP", "Reason": "15-minute pattern stop-loss is on the wrong side of the reversal close"})
            return result
        risk = abs(entry - float(stop))
        if risk <= 0:
            result.update({"Signal": "INVALID SETUP", "Reason": "15-minute reversal close and pattern stop-loss are equal"})
            return result
        lot_size = int(contract.get("Lot Size") or 0)
        target = entry + 2 * risk if direction == "BUY" else entry - 2 * risk
        result.update({
            "Signal": direction, "Entry": round(entry, 2),
            "Stop Loss": round(float(stop), 2), "Target": round(target, 2),
            "Reason": f"{reason}; 15-minute reversal-candle volume passed; signal levels are independent of position sizing",
        })
        if lot_size <= 0:
            result.update({
                "Lots": 0, "Quantity": 0, "Planned Risk (₹)": None,
                "Risk Status": "LOT SIZE UNAVAILABLE",
                "Reason": "Qualified directional signal; Dhan instrument master did not provide a valid lot size, so position sizing cannot be calculated.",
            })
            return result
        risk_per_lot = risk * lot_size
        lots_2k = int(2000 // risk_per_lot) if risk_per_lot > 0 else 0
        lots_5k = int(5000 // risk_per_lot) if risk_per_lot > 0 else 0
        if lots_2k >= 1:
            lots, risk_status = lots_2k, "WITHIN ₹2,000"
        elif lots_5k >= 1:
            lots, risk_status = lots_5k, "ALTERNATIVE — UP TO ₹5,000"
        else:
            lots, risk_status = 0, "NO WHOLE LOT ≤₹5,000"
        quantity = lots * lot_size
        planned_risk = risk * quantity if quantity else 0.0
        result.update({
            "Lots": lots, "Quantity": quantity,
            "Planned Risk (₹)": round(planned_risk, 2),
            "One Lot Risk (₹)": round(risk_per_lot, 2),
            "Alternative Lots (≤₹5,000)": lots_5k if lots_2k < 1 else 0,
            "Alternative Quantity (≤₹5,000)": lots_5k * lot_size if lots_2k < 1 else 0,
            "Risk Status": risk_status,
            "Reason": f"{reason}; 15-minute reversal-candle volume passed; {risk_status}.",
        })
        return result
    except Exception as exc:
        error_text = str(exc)
        if "DH-901" in error_text or "Invalid_Authentication" in error_text or "invalid or expired" in error_text.lower():
            reason = "Dhan authentication failed (DH-901): renew DHAN_ACCESS_TOKEN in Streamlit Secrets, then restart the app."
        else:
            reason = f"MCX Dhan history unavailable: {type(exc).__name__}: {error_text[:100]}"
        result.update({"Signal": "NO DATA", "Feed Status": "ERROR", "Reason": reason})
        return result


# INDEX OPTIONS · separate panel matching the MCX options suggestion cards.
st.markdown('<div class="panel-heading panel-purple">🎯 &nbsp; INDEX OPTIONS (CE/PE) SUGGESTIONS</div>', unsafe_allow_html=True)
st.caption("Qualified 5-minute index reversal sets direction · BUY CE for bullish / BUY PE for bearish · liquid ATM/ITM contracts · premium entry, structural SL and 1:2 target · ₹2,000 maximum planned risk")
if "retained_index_option_signals" not in st.session_state:
    st.session_state.retained_index_option_signals = {}
if "stopped_index_option_keys" not in st.session_state:
    st.session_state.stopped_index_option_keys = set()
for candidate in index_rows:
    if candidate.get("Signal") in ("BUY", "SELL") and not signal_has_expired(candidate, "Latest Completed Candle (IST)"):
        option_key = f'{candidate["Index"]}|{candidate["Signal"]}|{candidate.get("Latest Completed Candle (IST)")}'
        if option_key in st.session_state.stopped_index_option_keys:
            continue
        existing = st.session_state.retained_index_option_signals.get(option_key)
        # Retry non-ready suggestions on the next refresh; preserve READY levels.
        if existing is None or existing.get("Status") != "READY":
            st.session_state.retained_index_option_signals[option_key] = scan_index_option_suggestion(candidate)
st.session_state.retained_index_option_signals = dict(
    sorted(
        st.session_state.retained_index_option_signals.items(),
        key=lambda item: pd.to_datetime(item[1].get("Signal Time (IST)"), format="%d %b %Y %H:%M", errors="coerce"),
        reverse=True,
    )[:30]
)
index_option_suggestions = list(st.session_state.retained_index_option_signals.values())
index_option_suggestions = sorted(
    index_option_suggestions,
    key=lambda item: pd.to_datetime(item.get("Signal Time (IST)"), format="%d %b %Y %H:%M", errors="coerce"),
    reverse=True,
)
# Long index-option suggestions are removed when a completed premium candle
# closes at or below their original structural stop.
active_index_options = {}
for option_key, suggestion in st.session_state.retained_index_option_signals.items():
    if signal_has_expired(suggestion, "Signal Time (IST)"):
        st.session_state.stopped_index_option_keys.add(option_key)
        continue
    if suggestion.get("Status") == "READY" and suggestion.get("Security ID"):
        try:
            option_candles = load_index_option_history(suggestion["Underlying"], str(suggestion["Security ID"]))
            if option_candles is not None and not option_candles.empty:
                premium_ltp = float(option_candles["Close"].iloc[-1])
                status = classify_trade_status("BUY", premium_ltp, suggestion.get("Entry"), suggestion.get("Stop Loss"), suggestion.get("Target"))
                if status in ("STOP-LOSS HIT", "TARGET REACHED"):
                    st.session_state.stopped_index_option_keys.add(option_key)
                    continue
                suggestion["LTP"] = premium_ltp
        except Exception:
            suggestion["Quote Status"] = "UNAVAILABLE — stop-loss not verified"
    if option_key not in st.session_state.stopped_index_option_keys:
        active_index_options[option_key] = suggestion
st.session_state.retained_index_option_signals = active_index_options
index_option_suggestions = list(active_index_options.values())
if not index_option_suggestions:
    st.info("No qualified index-options suggestions right now. A completed index reversal signal is required.")
else:
    st.caption(f"Showing {min(len(index_option_suggestions), 6)} latest index-options suggestions")
    for rank, suggestion in enumerate(index_option_suggestions[:6], start=1):
        if suggestion.get("Status") == "READY":
            option_status = suggestion.get("Quote Status", "READY")
            option_class = "signal-skip" if option_status != "READY" else "signal-buy"
            st.markdown(
                f'<div class="{option_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {suggestion["Underlying"]} · BUY {suggestion["Option Contract"]}</b><b>{option_status}</b></div>'
                f'<div style="font-size:11px;opacity:.78;margin:4px 0">Expiry {suggestion["Expiry"]} · {suggestion["Option Type"]} · Strike {suggestion["Strike"]:,.2f}</div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY ₹{suggestion["Entry"]:,.2f}</b><b>SL ₹{suggestion["Stop Loss"]:,.2f}</b><b>TARGET ₹{suggestion["Target"]:,.2f}</b><b>QTY {suggestion["Quantity"]:,} ({suggestion["Lots"]} lots)</b></div>'
                f'<div style="font-size:11px;margin-top:5px">Planned risk ₹{suggestion["Planned Risk (₹)"]:,.0f} · Premium outlay ₹{suggestion["Premium Outlay (₹)"]:,.0f} · Lot {suggestion["Lot Size"]}</div>'
                f'<div style="font-size:11px;margin-top:3px">Delta {suggestion["Delta"]} · Theta {suggestion["Theta"]} · IV {suggestion["IV"]}% · Volume {suggestion["Volume"]:,} · OI {suggestion["OI"]:,} · Spread {suggestion["Spread %"]}%</div></div>',
                unsafe_allow_html=True,
            )
        else:
            status = suggestion.get("Status", "TEMPORARILY UNAVAILABLE")
            reason = suggestion.get("Reason", "Option data is temporarily unavailable. Please retry shortly.")
            if status == "ERROR" or "502" in str(reason) or "<html" in str(reason).lower() or "<body" in str(reason).lower():
                status = "TEMPORARILY UNAVAILABLE"
                reason = "Dhan option data is temporarily unavailable. Please retry shortly."
            st.info(f'{suggestion.get("Underlying", "MCX")}: {status} · {reason}')


def filter_category(row: dict) -> str:
    """Map scanner rejection reasons to the same short labels for NSE and MCX."""
    reason = str(row.get("Reason", "")).lower()
    signal = str(row.get("Signal", ""))
    if signal == "NO DATA":
        if any(token in reason for token in ("dhan", "http ", "rate limit", "request failed", "history unavailable")):
            return "Dhan data request error"
        if any(token in reason for token in ("need six", "at least five", "insufficient", "preceding completed")):
            return "Insufficient candle data"
        if any(token in reason for token in ("no usable", "no valid completed", "returned no")):
            return "No candle data returned"
        return "Data unavailable"
    if signal == "ERROR":
        return "Data request error"
    if "09:00 opening candle" in reason:
        return "09:00 opening candle missing"
    if "09:15" in reason or "opening candle is missing" in reason:
        return "NSE opening candle missing"
    if "missing inside" in reason or "belong to today's" in reason or "must all belong" in reason:
        return "Incomplete current-session candle sequence"
    if "preceding pattern candle" in reason:
        return "Reversal-candle volume below 1.5x five-candle average"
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



# Reserve the classic NSE panel position, but run its slow stock scan after MCX.
nse_stock_panel = st.empty()
# Show last verified NSE cards immediately; replace them after the refresh scan.
with nse_stock_panel.container():
    cached_stock_signals = [
        item for item in st.session_state.get("retained_signals", [])
        if classify_trade_status(item.get("Signal"), item.get("LTP"), item.get("Entry"), item.get("Stop Loss"), item.get("Exit / Target (1:2)")) not in ("STOP-LOSS HIT", "TARGET REACHED")
    ]
    st.markdown('<div class="panel-heading panel-blue">🇮🇳 &nbsp; NSE STOCK SIGNALS</div>', unsafe_allow_html=True)
    st.caption("Refreshing market data · previous verified signals remain visible")
    for rank, signal in enumerate(cached_stock_signals[:6], start=1):
        st.markdown(
            f'<div class="signal-buy" style="margin:6px 0"><b>#{rank} · {signal.get("Stock", signal.get("Symbol", "NSE"))} ({signal.get("Symbol", "")})</b>'
            f'<div style="font-size:11px">ENTRY ₹{signal.get("Entry", 0):,.2f} · SL ₹{signal.get("Stop Loss", 0):,.2f} · TARGET ₹{signal.get("Exit / Target (1:2)", 0):,.2f}</div></div>',
            unsafe_allow_html=True,
        )

with nse_stock_panel.container():
    # Scan NIFTY 50 stocks with bounded workers; signal rules are unchanged.
    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(
            lambda item: scan_stock(item[0], item[1], index_quotes.get("NIFTY 50", {}).get("direction", "UNAVAILABLE")),
            STOCKS,
        ))
    result = pd.DataFrame(rows)
    
    # Keep the latest qualified reversal-candle signal per stock until a fresh one replaces it.
    if "retained_signals" not in st.session_state:
        st.session_state.retained_signals = []
    if "stopped_stock_signal_keys" not in st.session_state:
        st.session_state.stopped_stock_signal_keys = set()
    nifty_direction = index_quotes.get("NIFTY 50", {}).get("direction", "UNAVAILABLE")
    retained_by_symbol = {
        item["Symbol"]: item for item in st.session_state.retained_signals
        if not signal_has_expired(item, "Signal Time (IST)") and classify_trade_status(item.get("Signal"), item.get("LTP"), item.get("Entry"), item.get("Stop Loss"), item.get("Exit / Target (1:2)")) not in ("STOP-LOSS HIT", "TARGET REACHED")
    }
    for _, candidate in result.iterrows():
        symbol = candidate["Symbol"]
        candidate_key = (symbol, candidate.get("Signal"), candidate.get("Signal Time (IST)"))
        if candidate["Signal"] in ("BUY", "SELL") and (candidate_key in st.session_state.stopped_stock_signal_keys or signal_has_expired(candidate.to_dict(), "Signal Time (IST)")):
            continue
        if symbol in retained_by_symbol:
            for field in ("Today Open", "LTP"):
                if pd.notna(candidate.get(field)):
                    retained_by_symbol[symbol][field] = candidate[field]
        if candidate["Signal"] in ("BUY", "SELL") and symbol not in retained_by_symbol:
            retained_by_symbol[symbol] = candidate.to_dict()
    # Persist the removal so a stopped-out signal cannot return on a later rerun.
    for symbol, item in list(retained_by_symbol.items()):
        if classify_trade_status(item.get("Signal"), item.get("LTP"), item.get("Entry"), item.get("Stop Loss"), item.get("Exit / Target (1:2)")) in ("STOP-LOSS HIT", "TARGET REACHED"):
            st.session_state.stopped_stock_signal_keys.add((symbol, item.get("Signal"), item.get("Signal Time (IST)")))
            retained_by_symbol.pop(symbol, None)
    st.session_state.retained_signals = sorted(retained_by_symbol.values(), key=lambda item: pd.to_datetime(item.get("Signal Time (IST)"), format="%d %b %Y %H:%M:%S", errors="coerce"), reverse=True)
    top_signals = pd.DataFrame(st.session_state.retained_signals)
    if top_signals.empty:
        top_signals = pd.DataFrame(columns=result.columns.tolist())
    
    
    st.markdown('<div class="panel-heading panel-blue">🇮🇳 &nbsp; NSE STOCK SIGNALS</div>', unsafe_allow_html=True)
    st.caption("Freshest qualified signals appear first · each active signal stays visible until its stop-loss or target is reached")
    st.caption("BUY only when NIFTY 50 LTP is above both today's open and previous close; SELL only when below both · 5-minute reversal candle · volume above 1.5× prior-five average")
    if top_signals.empty:
        st.info("No qualified NSE 5-minute reversal-candle signals right now.")
        render_filter_summary(result.to_dict("records"))
    else:
        st.caption(f"Showing {min(len(top_signals), 6)} latest NIFTY 50 stock signals")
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
                f'<div style="font-size:11px;margin-top:4px">QTY {int(signal["Position Size (shares)"])} shares · Planned risk ₹{signal["Planned Risk (₹)"]:,.0f} · Reversal vol {signal["Volume vs avg prior 5x"]:.2f}× · Age {signal["Signal Age (min)"]:.1f} min</div></div>',
                unsafe_allow_html=True,
            )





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
  async function beep() {{
    try {{
      const AudioCtor = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtor) throw new Error("Web Audio is not supported");
      audio = audio || new AudioCtor();
      if (audio.state === "suspended") await audio.resume();
      if (audio.state !== "running") throw new Error("Browser audio is blocked");
      const now = audio.currentTime;
      [0, 0.24].forEach((offset) => {{
        const osc = audio.createOscillator();
        const gain = audio.createGain();
        osc.type = "sine"; osc.frequency.value = 880;
        gain.gain.setValueAtTime(0.0001, now + offset);
        gain.gain.exponentialRampToValueAtTime(0.32, now + offset + 0.025);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.19);
        osc.connect(gain); gain.connect(audio.destination);
        osc.start(now + offset); osc.stop(now + offset + 0.20);
      }});
      status.textContent = "Sound test played · alerts " + (enabled ? "ON" : "off");
      return true;
    }} catch (e) {{
      status.textContent = "Sound blocked: tap Enable again and check device/browser volume";
      return false;
    }}
  }}
  function showStatus() {{ status.textContent = enabled ? "Sound alerts ON · Indices + NSE + MCX" : "Sound alerts off"; }}
  enable.addEventListener("click", async () => {{
    enabled = true; localStorage.setItem(enabledKey, "1"); showStatus(); await beep();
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

st.markdown('<div class="panel-heading panel-gold">🪙 &nbsp; MCX COMMODITIES</div>', unsafe_allow_html=True)
st.caption("15-minute reversal candle · volume above 1.5× prior-five average · structure-based stop · 1:2 risk/reward · ₹2,000 maximum planned loss per trade")

# Keep diagnostics and sound-alert data defined even when the MCX market is closed
# or the broker request fails before the contract scan is initialized.
mcx_rows = []
mcx_signals = []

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
        if "retained_mcx_option_signals" not in st.session_state:
            st.session_state.retained_mcx_option_signals = {}
        for candidate in mcx_rows:
            if candidate.get("Signal") in ("BUY", "SELL") and not signal_has_expired(candidate, "Latest Completed Candle (IST)"):
                option_key = f'{candidate["Contract"]}|{candidate["Signal"]}|{candidate.get("Latest Completed Candle (IST)")}'
                existing = st.session_state.retained_mcx_option_signals.get(option_key)
                # Keep READY suggestions fixed to their original signal, but retry
                # unavailable/rejected suggestions on later refreshes as broker data arrives.
                if existing is None or existing.get("Status") != "READY":
                    st.session_state.retained_mcx_option_signals[option_key] = scan_mcx_option_suggestion(candidate)
        st.session_state.retained_mcx_option_signals = dict(
            sorted(
                st.session_state.retained_mcx_option_signals.items(),
                key=lambda item: pd.to_datetime(item[1].get("Signal Time (IST)"), format="%d %b %Y %H:%M", errors="coerce"),
                reverse=True,
            )[:30]
        )
        if "retained_mcx_signals" not in st.session_state:
            st.session_state.retained_mcx_signals = {}
        if "stopped_mcx_signal_keys" not in st.session_state:
            st.session_state.stopped_mcx_signal_keys = set()
        for candidate in mcx_rows:
            old = st.session_state.retained_mcx_signals.get(candidate["Contract"])
            if old:
                old["Today Open"] = candidate.get("Today Open", old.get("Today Open"))
                if pd.notna(candidate.get("LTP")):
                    old["LTP"] = candidate["LTP"]
            if candidate["Signal"] in ("BUY", "SELL") and not signal_has_expired(candidate, "Latest Completed Candle (IST)"):
                signal_key = (candidate["Contract"], candidate["Signal"], candidate.get("Latest Completed Candle (IST)"))
                if signal_key not in st.session_state.stopped_mcx_signal_keys:
                    if candidate["Contract"] not in st.session_state.retained_mcx_signals:
                        st.session_state.retained_mcx_signals[candidate["Contract"]] = candidate
        # Drop retained futures signals as soon as the latest quote confirms SL.
        for key, value in list(st.session_state.retained_mcx_signals.items()):
            if signal_has_expired(value, "Latest Completed Candle (IST)") or classify_trade_status(value.get("Signal"), value.get("LTP"), value.get("Entry"), value.get("Stop Loss"), value.get("Target")) in ("STOP-LOSS HIT", "TARGET REACHED"):
                st.session_state.stopped_mcx_signal_keys.add((key, value.get("Signal"), value.get("Latest Completed Candle (IST)")))
                st.session_state.retained_mcx_signals.pop(key, None)
        mcx_signals = sorted(st.session_state.retained_mcx_signals.values(), key=lambda item: pd.to_datetime(item.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)

    except Exception as exc:
        mcx_signals = sorted(st.session_state.get("retained_mcx_signals", {}).values(), key=lambda item: pd.to_datetime(item.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)[:6]
        st.error(f"Dhan MCX live data unavailable: {type(exc).__name__}: {str(exc)[:220]}")
        st.caption("The MCX panel retries automatically. NSE scanning continues independently.")
else:
    mcx_signals = sorted(st.session_state.get("retained_mcx_signals", {}).values(), key=lambda item: pd.to_datetime(item.get("Latest Completed Candle (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)[:6]

# Enforce the same expiry when MCX data is unavailable or its session is closed.
mcx_signals = [signal for signal in mcx_signals if not signal_has_expired(signal, "Latest Completed Candle (IST)")]

# Unified diagnostics list every scanned instrument, including MCX results.
# Build this only AFTER the MCX scan so its rows are present.
# Unified diagnostics list every scanned instrument, including those with no pattern candle.
# This exposes data failures and filter rejections without changing signal qualification.
diagnostic_rows = []
for segment, rows, instrument_key, pattern_key in [
    ("NSE STOCK", result.to_dict("records"), "Symbol", "Signal Name"),
    ("NSE INDEX", index_rows, "Index", "Pattern"),
    ("MCX", locals().get("mcx_rows", []), "Contract", "Pattern"),
]:
    for row in rows:
        diagnostic_rows.append({
            "Segment": segment,
            "Instrument": row.get(instrument_key),
            "Signal": row.get("Signal"),
            "Pattern": row.get(pattern_key, row.get("Pattern", "—")),
            "Feed Status": row.get("Feed Status", "NOT SEPARATELY REPORTED"),
            "Completed 5m Candles": row.get("Completed 5m Candles"),
            "Completed 15m Candles": row.get("Completed 15m Candles"),
            "Latest Completed Candle (IST)": row.get("Latest Completed Candle (IST)"),
            "Reversal Candle (IST)": row.get("Pattern Candle (IST)"),
            "Previous Candle OHLC": row.get("Previous Candle OHLC"),
            "Reversal OHLC": row.get("Pattern OHLC"),
            "Reversal Volume OK": row.get("Pattern Volume OK"),
            "Volume vs prior 5x": row.get("Pattern Volume vs prior 5x"),
            "Reason": row.get("Reason"),
        })
with st.expander("Full scan diagnostics · NSE stocks, indices and MCX", expanded=False):
    if diagnostic_rows:
        diagnostics_frame = pd.DataFrame(diagnostic_rows)
        st.caption(
            f"Scanned {len(diagnostics_frame)} instruments · "
            f"{int(diagnostics_frame['Signal'].isin(['BUY', 'SELL']).sum())} qualified directional signals · "
            f"{int(diagnostics_frame['Signal'].isin(['NO DATA', 'ERROR']).sum())} data issues"
        )
        st.dataframe(diagnostics_frame, use_container_width=True, hide_index=True)
    else:
        st.caption("No scan rows are available yet.")


# Render both MCX panels outside the session/scan try block so they remain visible
# when the market is closed or when the live feed raises an exception.
st.markdown('<div class="panel-heading panel-gold">📈 &nbsp; MCX FUTURES SIGNALS</div>', unsafe_allow_html=True)
if not mcx_session_active:
    st.info("MCX scanner is outside its 17:00–21:00 IST operating window. No new futures signals are generated now.")
if not mcx_signals:
    st.info("No retained MCX futures signals right now. A completed 15-minute reversal-candle signal is required.")
else:
    st.caption(f"Showing {min(len(mcx_signals), 6)} latest MCX reversal signals")
    for rank, signal in enumerate(mcx_signals[:6], start=1):
        risk_status = signal.get("Risk Status", "WITHIN ₹2,000")
        css_class = "signal-buy" if signal["Signal"] == "BUY" else "signal-sell"
        op, px = signal.get("Today Open"), signal.get("LTP")
        move = (px - op) if px is not None and op is not None and op else None
        move_line = f"Today open: ₹{move:+,.2f} ({move / op * 100:+.2f}%)" if move is not None and op else "Today open movement unavailable"
        size_line = (
            f'LOTS {signal["Lots"]} · QTY {signal["Quantity"]:,} · Planned risk ₹{signal["Planned Risk (₹)"]:,.0f}'
            if signal.get("Lots", 0) else
            f'No calculated size · One-lot risk ₹{signal.get("One Lot Risk (₹)", 0) or 0:,.0f}'
            if signal.get("One Lot Risk (₹)") is not None else "Position size unavailable"
        )
        st.markdown(
            f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Instrument"]} ({signal["Contract"]})</b><b>{signal["Signal"]} · {risk_status}</b></div>'
            f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Pattern"]} · 15m reversal only · Age {signal["Signal Age (min)"]:.1f} min</div>'
            f'<div style="font-size:11px;font-weight:700">{move_line}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY ₹{signal["Entry"]:,.2f}</b><b>SL ₹{signal["Stop Loss"]:,.2f}</b><b>TARGET ₹{signal["Target"]:,.2f}</b></div>'
            f'<div style="font-size:11px;margin-top:4px">{size_line} · {signal["Pattern Candle (IST)"]} IST</div>'
            + (f'<div style="font-size:11px;font-weight:700;color:#ffcf83;margin-top:4px">{signal.get("Reason", "")}</div>' if risk_status != "WITHIN ₹2,000" else '') + '</div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="panel-heading panel-pink">🎯 &nbsp; MCX OPTIONS (CE/PE) SUGGESTIONS</div>', unsafe_allow_html=True)
st.caption("Underlying reversal sets direction · BUY CE for bullish / BUY PE for bearish · liquid ATM/ITM contracts · primary whole-lot size up to ₹2,000; if none fits, show an alternative up to ₹5,000 · structural option SL and 1:2 target remain unchanged")
# Check option premium itself against the stop; underlying movement is not enough.
if "stopped_mcx_option_keys" not in st.session_state:
    st.session_state.stopped_mcx_option_keys = set()
active_mcx_options = {}
for option_key, suggestion in st.session_state.get("retained_mcx_option_signals", {}).items():
    if signal_has_expired(suggestion, "Signal Time (IST)"):
        st.session_state.stopped_mcx_option_keys.add(option_key)
        continue
    if option_key in st.session_state.stopped_mcx_option_keys:
        continue
    if suggestion.get("Entry") is not None and suggestion.get("Stop Loss") is not None and suggestion.get("Target") is not None and suggestion.get("Security ID"):
        try:
            option_candles = load_mcx_option_history(str(suggestion["Security ID"]))
            if option_candles is not None and not option_candles.empty:
                premium_ltp = float(option_candles["Close"].iloc[-1])
                status = classify_trade_status("BUY", premium_ltp, suggestion.get("Entry"), suggestion.get("Stop Loss"), suggestion.get("Target"))
                if status in ("STOP-LOSS HIT", "TARGET REACHED"):
                    st.session_state.stopped_mcx_option_keys.add(option_key)
                    continue
                suggestion["LTP"] = premium_ltp
        except Exception:
            suggestion["Quote Status"] = "UNAVAILABLE — stop-loss not verified"
    if option_key not in st.session_state.stopped_mcx_option_keys:
        active_mcx_options[option_key] = suggestion
st.session_state.retained_mcx_option_signals = active_mcx_options
option_suggestions = sorted(active_mcx_options.values(), key=lambda item: pd.to_datetime(item.get("Signal Time (IST)"), format="%d %b %Y %H:%M", errors="coerce"), reverse=True)
if not mcx_session_active:
    st.info("MCX market is outside its 17:00–21:00 IST scanning window. New options suggestions are paused; retained suggestions remain visible.")
if not option_suggestions:
    st.info("No retained MCX options suggestions right now. A completed underlying reversal signal and valid option-chain data are required.")
else:
    st.caption(f"Showing {min(len(option_suggestions), 6)} latest MCX options suggestions")
    for rank, suggestion in enumerate(option_suggestions[:6], start=1):
        if suggestion.get("Entry") is not None and suggestion.get("Stop Loss") is not None and suggestion.get("Target") is not None:
            status = suggestion.get("Quote Status") or suggestion.get("Status", "SIGNAL")
            sized = bool(suggestion.get("Quantity"))
            css_class = "signal-buy" if sized else "signal-skip"
            size_line = (
                f'QTY {suggestion["Quantity"]:,} ({suggestion["Lots"]} lots) · Planned risk ₹{suggestion["Planned Risk (₹)"]:,.0f}'
                if sized else
                f'No eligible lots · One-lot risk ₹{suggestion.get("One Lot Risk (₹)", 0) or 0:,.0f}'
                if suggestion.get("One Lot Risk (₹)") is not None else "Position size unavailable"
            )
            premium_line = f'Premium outlay ₹{suggestion["Premium Outlay (₹)"]:,.0f} · ' if suggestion.get("Premium Outlay (₹)") is not None else ""
            st.markdown(
                f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {suggestion["Underlying"]} · BUY {suggestion.get("Option Contract") or suggestion.get("Option Type")}</b><b>{status}</b></div>'
                f'<div style="font-size:11px;opacity:.78;margin:4px 0">Expiry {suggestion.get("Expiry") or "—"} · ATM/ITM · Long option only</div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY ₹{suggestion["Entry"]:,.2f}</b><b>SL ₹{suggestion["Stop Loss"]:,.2f}</b><b>TARGET ₹{suggestion["Target"]:,.2f}</b></div>'
                f'<div style="font-size:11px;margin-top:5px">{size_line} · {premium_line}Lot {suggestion.get("Lot Size") or "unavailable"}</div>'
                f'<div style="font-size:11px;margin-top:3px">Delta {suggestion.get("Delta")} · Theta {suggestion.get("Theta")} · IV {suggestion.get("IV")}% · Volume {suggestion.get("Volume")} · OI {suggestion.get("OI")} · Spread {suggestion.get("Spread %")}%</div>'
                f'<div style="font-size:11px;margin-top:4px">{suggestion.get("Reason", "")}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.warning(f'{suggestion.get("Underlying")}: {suggestion.get("Status")} · {suggestion.get("Reason")}')


# Keep devotional and mindset panels after all market sections.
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
# Keep the mantra control on the right, with the devotional panel at the bottom.
if "show_daily_mantra" not in st.session_state:
    st.session_state.show_daily_mantra = True
_, mantra_button_col = st.columns([5, 1])
with mantra_button_col:
    if st.button("Hide Mantra" if st.session_state.show_daily_mantra else "Today's Mantra", key="daily_mantra_toggle", use_container_width=True):
        st.session_state.show_daily_mantra = not st.session_state.show_daily_mantra

if st.session_state.show_daily_mantra:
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




mindset_title, mindset_message, mindset_practice = get_daily_trader_mindset()
mindset_date = datetime.now(IST).strftime("%d %b %Y")
st.markdown(
    '<div class="panel-heading panel-teal">🧠 &nbsp; TRADER\'S MINDSET</div>'
    f'<section class="trader-mindset"><div class="mindset-kicker">TODAY\'S DISCIPLINE REMINDER</div>'
    f'<div class="mindset-title">{mindset_title}</div>'
    f'<div class="mindset-message">{mindset_message}</div>'
    f'<div class="mindset-practice"><b>PUT IT INTO PRACTICE:</b> {mindset_practice}</div>'
    f'<div class="mindset-date">Daily reminder · {mindset_date} IST</div></section>',
    unsafe_allow_html=True,
)
