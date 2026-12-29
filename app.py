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
from dhan_data import get_dhan_client, get_dhan_history, get_mcx_live_quotes, get_mcx_front_contracts, get_mcx_history, get_index_history, get_all_index_quotes

from scanner_logic import (detect_reversal_setup, confirm_immediate_breakout, fetch_constituent_safely, parse_constituents_csv, latest_common_timestamp, valid_stop_for_direction, confirm_pattern_volume, confirm_breakout_volume, validate_ohlcv, has_consecutive_bars, classify_breadth, MCX_RUPEES_PER_POINT_PER_LOT, calculate_mcx_position_size, validate_ohlc, classify_index_direction)

st.set_page_config(
    page_title="Indices + NSE + MCX Trading Signals",
    page_icon="📈",
    layout="wide",
)

# Official NSE Indices Nifty 50 constituent CSV; cached for 24 hours.
NIFTY50_CONSTITUENTS_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"
MIN_BREADTH_COVERAGE = 50  # Require all 50 constituents on one common completed 5-minute bar.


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


def completed_intraday_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only fully closed Dhan 5-minute candles, with timestamps in IST."""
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
    return frame[(frame.index + pd.Timedelta('5min')) <= now]


@st.cache_data(ttl=60, show_spinner=False)
def load_history(symbol: str) -> pd.DataFrame:
    return completed_intraday_candles(get_dhan_history(symbol, days=5))



INDEX_NAMES = ["NIFTY 50", "BANK NIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY"]

@st.cache_data(ttl=60, show_spinner=False)
def load_index_history(index_name: str) -> pd.DataFrame:
    frame = get_index_history(index_name)
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    frame = frame[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce").dropna()
    if not validate_ohlc(frame):
        return pd.DataFrame()
    return frame[(frame.index + pd.Timedelta("5min")) <= pd.Timestamp.now(tz=IST)]


def scan_index(index_name: str, market_direction: str = "UNAVAILABLE") -> dict:
    now = datetime.now(IST)
    result = {"Index": index_name, "Market Direction": market_direction, "Signal": "NO SIGNAL", "Pattern": "—", "Entry": None, "Stop Loss": None, "Target": None, "Signal Age (min)": None, "Latest Completed Candle (IST)": None, "Reason": "No qualified reversal and immediate breakout"}
    if not (time(9, 15) <= now.time().replace(tzinfo=None) < time(15, 30)):
        result.update({"Signal": "OUTSIDE SESSION", "Reason": "Index scanner window is 09:15–15:30 IST"})
        return result
    try:
        candles = load_index_history(index_name)
        if candles is None or candles.empty:
            result.update({"Signal": "NO DATA", "Reason": "Dhan returned no valid completed 5-minute index candles"})
            return result
        result["Latest Completed Candle (IST)"] = (candles.index[-1] + pd.Timedelta("5min")).strftime("%d %b %Y %H:%M")
        today = now.date()
        today_candles = candles[[ts.date() == today for ts in candles.index]]
        if today_candles.empty or today_candles.index[0].time().replace(tzinfo=None) != time(9, 15):
            result.update({"Signal": "FILTERED", "Reason": "09:15 index opening candle unavailable; daily-open alignment cannot be verified"})
            return result
        if len(today_candles) < 6:
            result.update({"Signal": "NO DATA", "Reason": "At least six completed 5-minute candles are required"})
            return result
        recent = today_candles.iloc[-6:]
        if not has_consecutive_bars(recent.index, 5):
            result.update({"Signal": "FILTERED", "Reason": "A 5-minute candle is missing in the setup/breakout sequence"})
            return result
        signal_time = recent.index[-1] + pd.Timedelta("5min")
        age = max(0.0, (pd.Timestamp.now(tz=IST) - signal_time).total_seconds() / 60)
        result["Signal Age (min)"] = round(age, 1)
        p3, p2, p1, pattern_bar, breakout = [today_candles.iloc[i] for i in (-5, -4, -3, -2, -1)]
        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            return result
        pattern, direction, stop, _ = setup
        result["Pattern"] = pattern
        close = float(breakout["Close"])
        if not confirm_immediate_breakout(direction, close, float(pattern_bar["High"]), float(pattern_bar["Low"])):
            result.update({"Signal": "FILTERED", "Reason": "Immediate next 5-minute candle did not close beyond the pattern high/low"})
            return result
        required_market_direction = "BULLISH" if direction == "BUY" else "BEARISH"
        if market_direction != required_market_direction:
            result.update({
                "Signal": "FILTERED",
                "Reason": f"{direction} setup blocked: {index_name} price direction is {market_direction}; {required_market_direction} alignment is required",
            })
            return result
        index_open = float(today_candles["Open"].iloc[0])
        if direction == "BUY" and close <= index_open:
            result.update({"Signal": "FILTERED", "Reason": "BUY blocked: breakout close is not above this index's 09:15 open"})
            return result
        if direction == "SELL" and close >= index_open:
            result.update({"Signal": "FILTERED", "Reason": "SELL blocked: breakout close is not below this index's 09:15 open"})
            return result
        if not valid_stop_for_direction(direction, close, stop):
            result.update({"Signal": "INVALID SETUP", "Reason": "Pattern stop-loss is on the wrong side of index entry"})
            return result
        risk = abs(close - float(stop))
        if not pd.notna(risk) or risk <= 0:
            result.update({"Signal": "INVALID SETUP", "Reason": "Index entry and stop-loss are equal or invalid"})
            return result
        target = close + 2 * risk if direction == "BUY" else close - 2 * risk
        result.update({"Signal": direction, "Entry": close, "Stop Loss": float(stop), "Target": target, "Reason": "Qualified index spot setup; volume is not available for spot indices"})
        return result
    except Exception as exc:
        result.update({"Signal": "NO DATA", "Reason": f"Dhan index history unavailable: {type(exc).__name__}: {str(exc)[:160]}"})
        return result

def _session_date(index_value) -> object:
    ts = pd.Timestamp(index_value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST)
    return ts.date()


@st.cache_data(ttl=60, show_spinner=False)
def load_previous_close(symbol: str):
    """Use the latest Dhan candle close strictly before today's IST date."""
    candles = load_history(symbol)
    today = datetime.now(IST).date()
    prior = candles[[_session_date(idx) < today for idx in candles.index]]
    values = pd.to_numeric(prior["Close"], errors="coerce").dropna()
    return float(values.iloc[-1]) if len(values) else None


@st.cache_data(ttl=60, show_spinner=False)
def get_nifty_breadth() -> dict:
    """Calculate breadth at the latest timestamp shared by all 50 constituents."""
    with ThreadPoolExecutor(max_workers=8) as executor:
        constituent_data = list(executor.map(
            lambda item: fetch_constituent_safely(item, load_previous_close, load_history, pd.DataFrame),
            STOCKS,
        ))
    valid = [(symbol, float(previous_close), candles) for symbol, previous_close, candles, error in constituent_data if previous_close is not None and candles is not None and not candles.empty]
    failures = [{"symbol": symbol, "error": error} for symbol, previous_close, candles, error in constituent_data if error]
    no_prior_close = [symbol for symbol, previous_close, candles, error in constituent_data if not error and previous_close is None]
    no_candles = [symbol for symbol, previous_close, candles, error in constituent_data if not error and (candles is None or candles.empty)]
    reference_time = latest_common_timestamp([candles for _, _, candles in valid]) if len(valid) == len(STOCKS) else None
    advances = declines = unchanged = 0
    if reference_time is not None:
        for _, previous_close, candles in valid:
            ltp = float(candles.loc[reference_time, "Close"])
            tolerance = max(previous_close * 0.00005, 0.01)
            if ltp > previous_close + tolerance:
                advances += 1
            elif ltp < previous_close - tolerance:
                declines += 1
            else:
                unchanged += 1
    coverage = advances + declines + unchanged
    missing = len(STOCKS) - coverage
    ratio = advances / declines if declines else (float("inf") if advances else None)
    return {"advances": advances, "declines": declines, "unchanged": unchanged, "missing": missing, "ratio": ratio, "coverage": coverage, "reference_time": reference_time.isoformat() if reference_time is not None else None, "failures": failures[:5], "no_prior_close": no_prior_close[:5], "no_candles": no_candles[:5]}

def get_market_direction(breadth: dict) -> dict:
    """Classify breadth only when its common 5-minute candle is sufficiently recent."""
    a, d = breadth["advances"], breadth["declines"]
    reference_time = breadth.get("reference_time")
    stale = True
    if reference_time:
        bar_end = pd.Timestamp(reference_time) + pd.Timedelta('5min')
        stale = (pd.Timestamp.now(tz=IST) - bar_end).total_seconds() > 15 * 60
    if breadth["coverage"] < MIN_BREADTH_COVERAGE:
        direction, reason = "UNAVAILABLE", f"Insufficient synchronized Nifty 50 breadth coverage (need at least {MIN_BREADTH_COVERAGE} constituents)"
    elif stale:
        direction, reason = "UNAVAILABLE", "Synchronized breadth candle is older than 15 minutes"
    else:
        direction, reason = classify_breadth(
            breadth["advances"], breadth["declines"], breadth["unchanged"],
            minimum_directional=25, minimum_ratio=1.2,
        )
    return {"direction": direction, "breadth": breadth, "reason": reason}

def scan_stock(name: str, symbol: str, nifty_direction: str, breadth_reference_time: str | None = None) -> dict:
    detected_at = datetime.now(IST)
    if not (time(9, 0) <= detected_at.time().replace(tzinfo=None) < time(16, 0)):
        return {
            "Stock": name, "Symbol": symbol, "Signal Name": "—", "Signal": "OUTSIDE SESSION",
            "Nifty Direction": nifty_direction, "Reversal": "—", "Freshness": "—",
            "Signal Time (IST)": "—", "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
            "Signal Age (min)": None, "Entry": None, "Stop Loss": None, "Exit / Target (1:2)": None,
            "Position Size (shares)": 0, "Planned Risk (₹)": 0.0, "Volume vs avg prior 5x": None, "LTP": None,
            "Reason": "NSE scanner window is 09:00–16:00 IST",
        }
    base = {
        "Stock": name, "Symbol": symbol, "Signal Name": "—", "Signal": "NO SIGNAL",
        "Nifty Direction": nifty_direction, "Reversal": "—", "Freshness": "—",
        "Signal Time (IST)": "—", "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
        "Signal Age (min)": None, "Entry": None, "Stop Loss": None, "Exit / Target (1:2)": None,
        "Position Size (shares)": 0, "Planned Risk (₹)": 0.0, "Volume vs avg prior 5x": None, "LTP": None,
        "Reason": "No reversal pattern followed by a confirmed next-candle breakout",
    }
    try:
        candles = load_history(symbol)
        if breadth_reference_time is not None:
            reference_bar = pd.Timestamp(breadth_reference_time)
            candles = candles.loc[candles.index <= reference_bar]
            if candles.empty or candles.index[-1] != reference_bar:
                base["Signal"] = "FILTERED"
                base["Reason"] = "No stock candle at the synchronized Nifty breadth timestamp"
                return base
        if len(candles) < 6:
            base["Signal"] = "NO DATA"
            base["Reason"] = "Need six completed 5-minute candles for pattern, breakout and volume checks"
            return base

        # Do not construct a reversal or breakout from bars carried over from
        # the prior session. All six bars used by the prior-five volume, pattern/trend
        # lookback and its immediate breakout must belong to today's IST session.
        today = datetime.now(IST).date()
        required_session_bars = candles.iloc[-6:]
        if not has_consecutive_bars(required_session_bars.index, 5):
            base["Signal"] = "FILTERED"
            base["Reason"] = "A 5-minute candle is missing inside the setup/breakout sequence"
            return base
        if any(ts.date() != today for ts in required_session_bars.index):
            base["Signal"] = "FILTERED"
            base["Reason"] = "Pattern, breakout and prior-five volume candles must all belong to today's IST session"
            return base

        # Pattern is always the penultimate completed candle. The latest
        # completed candle is the one and only immediate breakout candle.
        p3, p2, p1, pattern_bar, breakout = [candles.iloc[i] for i in (-5, -4, -3, -2, -1)]
        pattern_time = candles.index[-2]
        signal_time = candles.index[-1] + pd.Timedelta('5min')
        age = max(0.0, (pd.Timestamp.now(tz=IST) - signal_time).total_seconds() / 60)
        base["Signal Time (IST)"] = signal_time.strftime("%d %b %Y %H:%M:%S")
        base["Signal Age (min)"] = round(age, 1)
        base["Freshness"] = "FRESH" if age <= 10 else "STALE"

        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)

        breakout_close = float(breakout["Close"])
        base["LTP"] = round(breakout_close, 2)
        if setup is None:
            return base

        pattern, direction, stop, reason = setup
        if not confirm_pattern_volume(p2, p1, pattern_bar, pattern):
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} rejected: key reversal candle volume must exceed the preceding pattern candle"
            return base

        base["Signal Name"] = pattern
        base["Reversal"] = "Bullish reversal" if direction == "BUY" else "Bearish reversal"

        # Breakout is mandatory on the immediately following completed candle.
        breakout_confirmed = confirm_immediate_breakout(
            direction, breakout_close, float(pattern_bar["High"]), float(pattern_bar["Low"])
        )
        if not breakout_confirmed:
            base["Signal"] = "FILTERED"
            base["Reason"] = (
                f"{pattern} detected on {pattern_time.strftime('%H:%M')} but next completed "
                f"candle did not close {'above pattern high' if direction == 'BUY' else 'below pattern low'}"
            )
            return base

        # Use the first completed 5-minute candle of this stock's current IST session.
        today = datetime.now(IST).date()
        today_candles = candles[[ts.date() == today for ts in candles.index]].copy()
        if today_candles.empty:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: today's stock opening candle is unavailable"
            return base
        if today_candles.index[0].time().replace(tzinfo=None) != time(9, 15):
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: the 09:15 NSE opening candle is missing"
            return base
        stock_today_open = float(today_candles["Open"].iloc[0])
        open_ok = breakout_close > stock_today_open if direction == "BUY" else breakout_close < stock_today_open
        if not open_ok:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: close is not {'above' if direction == 'BUY' else 'below'} this stock's today's open"
            return base

        # Breakout volume must be at least 1.75x the average of the five completed candles immediately before it.
        prior_volumes = pd.to_numeric(candles["Volume"].iloc[-6:-1], errors="coerce")
        breakout_volume = pd.to_numeric(pd.Series([breakout.get("Volume")]), errors="coerce").iloc[0]
        volume_ok, volume_multiple = confirm_breakout_volume(prior_volumes, breakout_volume)
        base["Volume vs avg prior 5x"] = round(volume_multiple, 2) if volume_multiple is not None else None
        if not volume_ok:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: breakout volume must be at least 1.75x the average of the previous five completed candles"
            return base

        allowed_direction = "BULLISH" if direction == "BUY" else "BEARISH"
        if nifty_direction != allowed_direction:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: Nifty is {nifty_direction}; only {allowed_direction} aligned signals are allowed"
            return base

        entry = breakout_close
        if not valid_stop_for_direction(direction, entry, stop):
            base["Signal"] = "INVALID SETUP"
            base["Reason"] = "Pattern stop-loss is not on the correct side of the breakout entry"
            return base
        risk = abs(entry - stop)
        if risk <= 0:
            base["Signal"] = "INVALID SETUP"
            base["Reason"] = "Entry and pattern stop-loss are at the same price"
            return base
        qty = int(2000 // risk)
        if qty < 1:
            base["Signal"] = "POSITION SIZE TOO SMALL"
            base["Entry"] = round(entry, 2)
            base["Stop Loss"] = round(stop, 2)
            base["Reason"] = "One share would exceed the ₹2,000 planned-risk limit"
            return base

        target = entry + 2 * risk if direction == "BUY" else entry - 2 * risk
        base.update({
            "Signal": direction, "Entry": round(entry, 2), "Stop Loss": round(stop, 2),
            "Exit / Target (1:2)": round(target, 2), "Position Size (shares)": qty,
            "Planned Risk (₹)": round(qty * risk, 2),
            "Reason": reason.replace("waiting for next-candle breakout", "confirmed by next-candle breakout"),
        })
        return base
    except Exception as exc:
        base["Signal"] = "NO DATA"
        base["Reason"] = f"Dhan intraday data unavailable: {str(exc)[:180]}"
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

if nse_session_active:
    nifty = get_market_direction(get_nifty_breadth())
else:
    empty_breadth = {
        "advances": 0, "declines": 0, "unchanged": 0, "missing": 50,
        "ratio": None, "coverage": 0, "reference_time": None,
        "failures": [], "no_prior_close": [], "no_candles": [],
    }
    nifty = {"direction": "OUTSIDE SESSION", "breadth": empty_breadth,
             "reason": "NSE scanner window is 09:00–16:00 IST"}

@st.cache_data(ttl=60, show_spinner=False)
def load_all_index_quotes():
    return get_all_index_quotes()


st.subheader("INDEX PRICE DIRECTION · LIVE FILTER")
st.caption("One batched Dhan quote · BULLISH only when LTP is above today's open and previous close · BEARISH only when below both")
if time(9, 15) <= now.time().replace(tzinfo=None) < time(15, 30):
    try:
        index_quotes = load_all_index_quotes()
    except Exception as exc:
        index_quotes = {name: {"direction": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {str(exc)[:120]}"} for name in INDEX_NAMES}
    quote_cols = st.columns(5)
    for col, index_name in zip(quote_cols, INDEX_NAMES):
        quote = index_quotes.get(index_name, {"direction": "UNAVAILABLE"})
        direction = quote.get("direction", "UNAVAILABLE")
        card_class = "signal-buy" if direction == "BULLISH" else "signal-sell" if direction == "BEARISH" else "index-neutral"
        if direction in ("BULLISH", "BEARISH"):
            details = (
                f'LTP {quote["ltp"]:,.2f}<br>'
                f'Open {quote["open"]:,.2f} · Prev close {quote["previous_close"]:,.2f}<br>'
                f'vs open {quote["open_change_pct"]:+.2f}% · vs prev close {quote["previous_close_change_pct"]:+.2f}%'
            )
        else:
            details = quote.get("reason", "Direction unavailable")
        col.markdown(
            f'<div class="{card_class}" style="min-height:112px">'
            f'<div style="font-size:.78rem;font-weight:800">{index_name}</div>'
            f'<div style="font-size:.9rem;margin:4px 0">{direction}</div>'
            f'<div style="font-size:.68rem;line-height:1.45;font-weight:500">{details}</div></div>',
            unsafe_allow_html=True,
        )
else:
    index_quotes = {name: {"direction": "OUTSIDE SESSION", "reason": "Index quote filter operates 09:15–15:30 IST"} for name in INDEX_NAMES}
    st.info("Index direction filter is outside its 09:15–15:30 IST operating window.")

st.subheader("NIFTY MARKET BIAS")
breadth = nifty["breadth"]
ratio = breadth["ratio"]
ratio_text = f"{ratio:.2f}" if ratio is not None and ratio != float("inf") else ("∞" if ratio == float("inf") else "—")
b1, b2, b3 = st.columns(3)
b1.metric("Nifty direction", nifty["direction"])
b2.metric("Advances / declines", f'{breadth["advances"]} / {breadth["declines"]}')
b3.metric("A/D ratio", ratio_text)
st.caption(f'Breadth {breadth["coverage"]}/50 · {nifty["reason"]}')
if breadth["coverage"] < MIN_BREADTH_COVERAGE:
    with st.expander("Dhan feed diagnostics", expanded=True):
        if breadth.get("failures"):
            st.error("Dhan request errors: " + " · ".join(f'{x["symbol"]}: {x["error"]}' for x in breadth["failures"]))
        if breadth.get("no_candles"):
            st.warning("No valid 5-minute candles: " + ", ".join(breadth["no_candles"]))
        if breadth.get("no_prior_close"):
            st.warning("Previous-session close unavailable: " + ", ".join(breadth["no_prior_close"]))
        st.caption("Only the first five affected symbols are shown. Signals remain blocked until all 50 constituents are synchronized.")



# Index spot signals are directional references for manual options decisions;
# entry/SL/target are index points, not option-premium prices.
st.subheader("📊 INDICES · OPTIONS UNDERLYINGS")
st.caption("NIFTY 50 · BANK NIFTY · SENSEX · FINNIFTY · MIDCPNIFTY")
st.caption("5-minute completed index candles · own LTP/open/previous-close direction filter · no volume filter (spot index volume unavailable) · 1:2 target · max 10 signals")
index_rows = [scan_index(name, index_quotes.get(name, {}).get("direction", "UNAVAILABLE")) for name in INDEX_NAMES]
if "retained_index_signals" not in st.session_state:
    st.session_state.retained_index_signals = {}
for candidate in index_rows:
    if candidate["Signal"] in ("BUY", "SELL"):
        st.session_state.retained_index_signals[candidate["Index"]] = candidate
index_signals = list(st.session_state.retained_index_signals.values())
if index_signals:
    for rank, signal in enumerate(index_signals, start=1):
        is_buy = signal["Signal"] == "BUY"
        css_class = "signal-buy" if is_buy else "signal-sell"
        st.markdown(
            f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Index"]} SPOT</b><b>{signal["Signal"]}</b></div>'
            f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Pattern"]} · 5m · {signal["Signal Age (min)"]:.1f} min old</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY {signal["Entry"]:,.2f}</b><b>SL {signal["Stop Loss"]:,.2f}</b><b>TARGET {signal["Target"]:,.2f}</b></div>'
            f'<div style="font-size:11px;margin-top:4px">SPOT INDEX LEVELS · VOLUME NOT AVAILABLE · Completed {signal["Latest Completed Candle (IST)"]} IST</div></div>',
            unsafe_allow_html=True,
        )
else:
    st.info("No qualified index 5-minute signals right now. Mixed or unavailable index direction blocks new signals.")
    rejected = [f'{row["Index"]}: {row["Reason"]}' for row in index_rows if row["Signal"] not in ("NO SIGNAL", "OUTSIDE SESSION")]
    if rejected:
        st.caption(" · ".join(rejected[:3]))


# Scan stocks concurrently with bounded workers; breadth requests are also bounded.
with ThreadPoolExecutor(max_workers=8) as executor:
    rows = list(executor.map(
        lambda item: scan_stock(item[0], item[1], nifty["direction"], breadth.get("reference_time")),
        STOCKS,
    ))
result = pd.DataFrame(rows)

# Retain only signals whose actual candle-close age is within the 10-minute
# freshness window. Re-rank retained and newly detected candidates together.
eligible = result[
    (result["Signal"].isin(["BUY", "SELL"]))
    & (result["Freshness"] == "FRESH")
].copy()
eligible = eligible.dropna(subset=["Volume vs avg prior 5x"])

if "retained_signals" not in st.session_state:
    st.session_state.retained_signals = []
if "retained_direction" not in st.session_state:
    st.session_state.retained_direction = nifty["direction"]

direction = nifty["direction"]
if direction not in ("BULLISH", "BEARISH") or direction != st.session_state.retained_direction:
    st.session_state.retained_signals = []
st.session_state.retained_direction = direction

# Recalculate age on every rerun so retained cards expire even when the setup
# is no longer the scanner's latest two-candle pattern.
now_ist = datetime.now(IST)
retained_by_key = {}
for item in st.session_state.retained_signals:
    try:
        signal_time = datetime.strptime(
            item["Signal Time (IST)"], "%d %b %Y %H:%M:%S"
        ).replace(tzinfo=IST)
        age = max(0.0, (now_ist - signal_time).total_seconds() / 60)
        if age <= 10:
            item["Signal Age (min)"] = round(age, 1)
            item["Freshness"] = "FRESH"
            retained_by_key[item["Signal Key"]] = item
    except (KeyError, TypeError, ValueError):
        continue

for _, candidate in eligible.iterrows():
    signal_key = (
        f'{candidate["Symbol"]}|{candidate["Signal"]}|'
        f'{candidate["Signal Time (IST)"]}'
    )
    item = candidate.to_dict()
    item["Signal Key"] = signal_key
    retained_by_key[signal_key] = item

ranked_signals = sorted(
    retained_by_key.values(),
    key=lambda item: (
        -(float(item.get("Volume vs avg prior 5x") or 0)),
        float(item.get("Signal Age (min)") or 0),
    ),
)
st.session_state.retained_signals = ranked_signals[:10]

top_signals = pd.DataFrame(st.session_state.retained_signals)
if top_signals.empty:
    top_signals = pd.DataFrame(columns=result.columns.tolist() + ["Signal Key"])
top_symbols = set(top_signals["Symbol"].tolist()) if not top_signals.empty else set()

# Current scan table distinguishes new candidates that did not make the
# retained three-card list. Previously retained cards remain in the panel.
for idx, row in result.iterrows():
    if row["Signal"] in ("BUY", "SELL") and row["Symbol"] not in top_symbols:
        result.at[idx, "Signal"] = "FILTERED"
        result.at[idx, "Reason"] = "Outside the top 10 fresh signals"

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
    if "older than 10 minutes" in reason:
        return "Latest completed candle is stale"
    if "preceding pattern candle" in reason:
        return "Reversal-candle volume not confirmed"
    if "breakout" in reason and "volume" in reason:
        return "Breakout volume below 1.75x five-candle average"
    if "immediate" in reason and "breakout" in reason or "next completed candle did not close" in reason:
        return "Immediate breakout not confirmed"
    if "today's open" in reason or "daily open" in reason:
        return "Price on wrong side of daily open"
    if "breadth" in reason or "nifty is" in reason:
        return "Nifty breadth alignment blocked"
    if "synchronized nifty breadth timestamp" in reason:
        return "No synchronized Nifty breadth candle"
    if "position size" in reason or signal == "POSITION SIZE TOO SMALL":
        return "Position-size risk limit"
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
st.caption("Up to 10 qualified setups")
nse_feed_status = (
    f"CONNECTED · {breadth['coverage']}/50 constituents synchronized"
    if breadth["coverage"] == 50 else
    f"DEGRADED · {breadth['coverage']}/50 constituents synchronized"
)
st.caption(f"NSE feed: {nse_feed_status}")
if top_signals.empty:
    st.info("No qualified NSE 5-minute signals right now.")
    render_filter_summary(result.to_dict("records"))
else:
    for rank, (_, signal) in enumerate(top_signals.iterrows(), start=1):
        is_buy = signal["Signal"] == "BUY"
        css_class = "signal-buy" if is_buy else "signal-sell"
        display_signal = "BUY" if is_buy else "SELL"
        st.markdown(
            f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Stock"]} ({signal["Symbol"]})</b><b>{display_signal}</b></div>'
            f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Signal Name"]} · {signal["Signal Time (IST)"]}</div>'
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
        "Timeframe": "5m", "Entry": None, "Stop Loss": None, "Target": None,
        "Signal Age (min)": None, "Volume vs avg prior 5x": None,
        "Lots": 0, "Risk per lot (₹)": None, "Planned Risk (₹)": 0.0,
        "₹ per point per lot": MCX_RUPEES_PER_POINT_PER_LOT.get(contract["Instrument"]),
        "Feed Status": "NO DATA", "Latest Completed Candle (IST)": None,
        "Reason": "No completed reversal pattern and immediate breakout",
    }
    try:
        candles = load_mcx_history(str(contract["Security ID"]))
        if candles is None or candles.empty:
            result.update({"Signal": "NO DATA", "Feed Status": "NO DATA", "Reason": "Dhan returned no usable completed 5-minute candles"})
            return result
        result["Latest Completed Candle (IST)"] = (candles.index[-1] + pd.Timedelta("5min")).strftime("%d %b %Y %H:%M")
        if len(candles) < 6:
            result.update({"Signal": "NO DATA", "Feed Status": "CONNECTED", "Reason": f"Feed returned only {len(candles)} usable completed candles; six are required"})
            return result
        result["Feed Status"] = "CONNECTED"
        today = now.date()
        recent = candles.iloc[-6:]
        if any(ts.date() != today for ts in recent.index):
            result.update({"Signal": "FILTERED", "Reason": "All setup and breakout candles must belong to today's MCX session"})
            return result
        if not has_consecutive_bars(recent.index, 5):
            result.update({"Signal": "FILTERED", "Reason": "A 5-minute candle is missing inside the setup/breakout sequence"})
            return result
        today_candles = candles[[ts.date() == today for ts in candles.index]]
        if today_candles.empty or today_candles.index[0].time().replace(tzinfo=None) != time(9, 0):
            result.update({"Signal": "FILTERED", "Reason": "MCX 09:00 opening candle unavailable; daily-open alignment cannot be verified"})
            return result
        commodity_open = float(today_candles["Open"].iloc[0])
        p3, p2, p1, pattern_bar, breakout = [candles.iloc[i] for i in (-5, -4, -3, -2, -1)]
        signal_time = candles.index[-1] + pd.Timedelta("5min")
        age = max(0.0, (pd.Timestamp.now(tz=IST) - signal_time).total_seconds() / 60)
        result["Signal Age (min)"] = round(age, 1)
        setup = detect_reversal_setup(p3, p2, p1, pattern_bar)
        if setup is None:
            return result
        pattern, direction, stop, reason = setup
        result["Pattern"] = pattern
        if not confirm_pattern_volume(p2, p1, pattern_bar, pattern):
            result.update({"Signal": "FILTERED", "Reason": "Reversal candle volume must exceed the preceding pattern candle"})
            return result
        close = float(breakout["Close"])
        if not confirm_immediate_breakout(direction, close, float(pattern_bar["High"]), float(pattern_bar["Low"])):
            result.update({"Signal": "FILTERED", "Reason": "Immediate next 5-minute candle did not close beyond the pattern high/low"})
            return result
        if direction == "BUY" and close <= commodity_open:
            result.update({"Signal": "FILTERED", "Reason": "BUY blocked: completed breakout close is not above this contract's today's open"})
            return result
        if direction == "SELL" and close >= commodity_open:
            result.update({"Signal": "FILTERED", "Reason": "SELL blocked: completed breakout close is not below this contract's today's open"})
            return result
        prior_volumes = pd.to_numeric(candles["Volume"].iloc[-6:-1], errors="coerce")
        breakout_volume = pd.to_numeric(pd.Series([breakout.get("Volume")]), errors="coerce").iloc[0]
        volume_ok, volume_multiple = confirm_breakout_volume(prior_volumes, breakout_volume)
        if not volume_ok:
            result.update({"Signal": "FILTERED", "Reason": "Breakout volume must be at least 1.75x the average of the previous five completed candles"})
            return result
        if not valid_stop_for_direction(direction, close, stop):
            result.update({"Signal": "INVALID SETUP", "Reason": "Pattern stop-loss is on the wrong side of entry"})
            return result
        risk = abs(close - float(stop))
        if risk <= 0:
            result.update({"Signal": "INVALID SETUP", "Reason": "Entry and stop-loss are equal"})
            return result
        # Position sizing is advisory only: it must never suppress a valid market signal.
        rupees_per_point = MCX_RUPEES_PER_POINT_PER_LOT.get(contract["Instrument"])
        sizing = (
            calculate_mcx_position_size(close, stop, rupees_per_point, max_risk=2000.0)
            if rupees_per_point is not None else
            {"lots": 0, "risk_per_lot": None, "planned_risk": 0.0}
        )
        sizing_note = ""
        if rupees_per_point is None:
            sizing_note = " Position size unavailable: contract multiplier not verified."
        elif sizing["lots"] < 1:
            sizing_note = f" One lot risk ₹{sizing['risk_per_lot']:,.2f} exceeds ₹2,000 planned-risk guide; signal retained, lots not suggested."
        result.update({
            "Signal": direction, "Entry": round(close, 2), "Stop Loss": round(float(stop), 2),
            "Target": round(close + 2 * risk if direction == "BUY" else close - 2 * risk, 2),
            "Volume vs avg prior 5x": round(volume_multiple, 2),
            "Lots": sizing["lots"], "Risk per lot (₹)": sizing["risk_per_lot"],
            "Planned Risk (₹)": sizing["planned_risk"],
            "Position Size Note": sizing_note.strip(),
            "Reason": reason + sizing_note,
        })
        return result
    except Exception as exc:
        result.update({"Signal": "NO DATA", "Feed Status": "ERROR", "Reason": f"MCX Dhan history unavailable: {str(exc)[:160]}"})
        return result


st.subheader("🟠 MCX · COMMODITIES")
st.caption("5-minute completed-candle signals · volume-confirmed breakout · structure-based stop · 1:2 target")
@st.cache_data(ttl=60, show_spinner=False)
def load_mcx_quotes():
    return get_mcx_live_quotes()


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
            if candidate["Signal"] in ("BUY", "SELL"):
                st.session_state.retained_mcx_signals[candidate["Contract"]] = candidate
        mcx_signals = list(st.session_state.retained_mcx_signals.values())
        st.markdown("#### MCX BUY / SELL SIGNALS")
        if not mcx_signals:
            st.info("No qualified MCX 5-minute signals right now.")

            render_filter_summary(mcx_rows)
        else:
            for rank, signal in enumerate(mcx_signals, start=1):
                css_class = "signal-buy" if signal["Signal"] == "BUY" else "signal-sell"
                st.markdown(
                    f'<div class="{css_class}"><div style="display:flex;justify-content:space-between;gap:8px"><b>#{rank} · {signal["Instrument"]} ({signal["Contract"]})</b><b>{signal["Signal"]}</b></div>'
                    f'<div style="font-size:11px;opacity:.78;margin:4px 0">{signal["Pattern"]} · 5m · Age {signal["Signal Age (min)"]:.1f} min</div>'
                    f'<div style="display:flex;flex-wrap:wrap;gap:14px"><b>ENTRY ₹{signal["Entry"]:,.2f}</b><b>SL ₹{signal["Stop Loss"]:,.2f}</b><b>TARGET ₹{signal["Target"]:,.2f}</b></div>'
                    f'<div style="font-size:11px;margin-top:4px">LOTS {int(signal["Lots"])} · Planned risk ₹{signal["Planned Risk (₹)"]:,.0f} · Risk/lot {("₹{:,.0f}".format(signal["Risk per lot (₹)"])) if signal["Risk per lot (₹)"] is not None else "N/A"} · Vol {signal["Volume vs avg prior 5x"]:.2f}×</div></div>',
                    unsafe_allow_html=True,
                )
    except Exception as exc:
        st.error(f"Dhan MCX live data unavailable: {type(exc).__name__}: {str(exc)[:220]}")
        st.caption("The MCX panel retries automatically. NSE scanning continues independently.")
else:
    mcx_signals = []
    st.markdown("#### MCX BUY / SELL SIGNALS")
    st.info("MCX scanner is outside its 09:00–21:30 IST operating window.")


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
      <div style="font-size:11px; color:#A8A8A8; margin-top:10px;">For devotion and positive focus; trading outcomes depend on risk management and market conditions.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
