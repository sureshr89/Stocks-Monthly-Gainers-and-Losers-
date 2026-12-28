from __future__ import annotations

from datetime import datetime, time
from concurrent.futures import ThreadPoolExecutor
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
    if "Volume" not in frame.columns:
        frame["Volume"] = float("nan")
    frame = frame[required + ["Volume"]].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=required).sort_index()
    now = pd.Timestamp.now(tz=IST)
    # Yahoo timestamps 5-minute bars at their opening time; exclude an unfinished bar.
    return frame[(frame.index + pd.Timedelta(minutes=5)) <= now]


@st.cache_data(ttl=30, show_spinner=False)
def load_history(symbol: str) -> pd.DataFrame:
    ticker = yf.Ticker(f"{symbol}.NS")
    raw = ticker.history(period="5d", interval="5m", auto_adjust=False, prepost=False)
    return completed_intraday_candles(raw)


def _session_date(index_value) -> object:
    ts = pd.Timestamp(index_value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST)
    return ts.date()


@st.cache_data(ttl=300, show_spinner=False)
def load_previous_close(symbol: str):
    """Use the most recent daily close strictly before today's IST date."""
    try:
        daily = yf.Ticker(f"{symbol}.NS").history(period="10d", interval="1d", auto_adjust=False)
        if daily is None or daily.empty or "Close" not in daily.columns:
            return None
        today = datetime.now(IST).date()
        prior = daily[[ _session_date(idx) < today for idx in daily.index ]]
        values = pd.to_numeric(prior["Close"], errors="coerce").dropna()
        return float(values.iloc[-1]) if len(values) else None
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def load_nifty_index_snapshot() -> dict:
    """Fetch Nifty 50's previous close, today's open and latest completed 5m close."""
    empty = {"previous_close": None, "today_open": None, "ltp": None,
             "change_prev_pct": None, "change_open_pct": None}
    try:
        ticker = yf.Ticker("^NSEI")
        daily = ticker.history(period="10d", interval="1d", auto_adjust=False)
        intraday = completed_intraday_candles(
            ticker.history(period="5d", interval="5m", auto_adjust=False, prepost=False)
        )
        if daily is None or daily.empty or intraday.empty:
            return empty
        today = datetime.now(IST).date()
        prior = daily[[ _session_date(idx) < today for idx in daily.index ]]
        today_rows = daily[[ _session_date(idx) == today for idx in daily.index ]]
        if prior.empty or today_rows.empty:
            return empty
        previous_close = float(pd.to_numeric(prior["Close"], errors="coerce").dropna().iloc[-1])
        today_open = float(pd.to_numeric(today_rows["Open"], errors="coerce").dropna().iloc[0])
        today_intraday = intraday[[ _session_date(idx) == today for idx in intraday.index ]]
        if today_intraday.empty:
            return empty
        ltp = float(today_intraday["Close"].iloc[-1])
        return {
            "previous_close": previous_close,
            "today_open": today_open,
            "ltp": ltp,
            "change_prev_pct": ((ltp - previous_close) / previous_close) * 100 if previous_close else None,
            "change_open_pct": ((ltp - today_open) / today_open) * 100 if today_open else None,
        }
    except Exception:
        return empty


@st.cache_data(ttl=30, show_spinner=False)
def get_nifty_breadth() -> dict:
    """Calculate breadth from one common latest 5-minute candle across constituents."""
    latest_by_symbol = {}
    timestamp_counts = {}
    missing = 0
    for _, symbol in STOCKS:
        previous_close = load_previous_close(symbol)
        candles = load_history(symbol)
        if previous_close is None or candles.empty:
            missing += 1
            continue
        bar_time = candles.index[-1]
        latest_by_symbol[symbol] = (previous_close, candles)
        timestamp_counts[bar_time] = timestamp_counts.get(bar_time, 0) + 1

    # Never mix constituent prices from different 5-minute intervals.
    common_times = [ts for ts, count in timestamp_counts.items() if count >= 40]
    reference_time = max(common_times) if common_times else None
    advances = declines = unchanged = 0
    if reference_time is not None:
        for previous_close, candles in latest_by_symbol.values():
            if reference_time not in candles.index:
                missing += 1
                continue
            ltp = float(candles.loc[reference_time, "Close"])
            tolerance = max(previous_close * 0.00005, 0.01)
            if ltp > previous_close + tolerance:
                advances += 1
            elif ltp < previous_close - tolerance:
                declines += 1
            else:
                unchanged += 1
    else:
        missing = len(STOCKS)

    ratio = advances / declines if declines else (float("inf") if advances else None)
    return {
        "advances": advances, "declines": declines, "unchanged": unchanged,
        "missing": missing, "ratio": ratio, "coverage": advances + declines + unchanged,
        "reference_time": reference_time.isoformat() if reference_time is not None else None,
    }


def get_market_direction(breadth: dict) -> dict:
    """Classify breadth only when its common 5-minute candle is sufficiently recent."""
    a, d = breadth["advances"], breadth["declines"]
    reference_time = breadth.get("reference_time")
    stale = True
    if reference_time:
        bar_end = pd.Timestamp(reference_time) + pd.Timedelta(minutes=5)
        stale = (pd.Timestamp.now(tz=IST) - bar_end).total_seconds() > 15 * 60
    if breadth["coverage"] < 40:
        direction, reason = "UNAVAILABLE", "Insufficient synchronized Nifty 50 breadth coverage (need at least 40 constituents)"
    elif stale:
        direction, reason = "UNAVAILABLE", "Synchronized breadth candle is older than 15 minutes"
    elif a > d:
        direction, reason = "BULLISH", "Nifty 50 advances exceed declines on the same 5-minute candle"
    elif d > a:
        direction, reason = "BEARISH", "Nifty 50 declines exceed advances on the same 5-minute candle"
    else:
        direction, reason = "MIXED / SIDEWAYS", "Nifty 50 advances and declines are equal"
    return {"direction": direction, "breadth": breadth, "reason": reason}

def scan_stock(name: str, symbol: str, nifty_direction: str, breadth_reference_time: str | None = None) -> dict:
    detected_at = datetime.now(IST)
    base = {
        "Stock": name, "Symbol": symbol, "Signal Name": "—", "Signal": "NO SIGNAL",
        "Nifty Direction": nifty_direction, "Reversal": "—", "Freshness": "—",
        "Signal Time (IST)": "—", "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
        "Signal Age (min)": None, "Entry": None, "Stop Loss": None, "Exit / Target (1:2)": None,
        "Position Size (shares)": 0, "Planned Risk (₹)": 0.0, "Volume vs prior 5x": None, "LTP": None,
        "Reason": "No confirmed reversal pattern on the latest completed 5-minute candles",
    }
    try:
        candles = load_history(symbol)
        if breadth_reference_time is not None:
            # Evaluate the stock on the exact same completed 5-minute bar used
            # for Nifty breadth, even if Yahoo has newer bars for this symbol.
            reference_bar = pd.Timestamp(breadth_reference_time)
            candles = candles.loc[candles.index <= reference_bar]
            if candles.empty or candles.index[-1] != reference_bar:
                base["Signal"] = "FILTERED"
                base["Reason"] = "No stock candle at the synchronized Nifty breadth timestamp"
                return base
        if len(candles) < 6:
            base["Signal"] = "NO DATA"
            base["Reason"] = "Need at least six completed 5-minute candles through the synchronized breadth candle"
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
        # Strict full-range engulfing: candle 2 must engulf candle 1's body AND wick range.
        # Bullish: previous red, current green; current body covers previous body,
        # current low <= previous low, and current high >= previous high.
        bullish_engulf = (
            c1 < o1 and c2 > o2
            and o2 <= c1 and c2 >= o1
            and l2 <= l1 and h2 >= h1
            and body2 > body1
        )
        # Bearish: previous green, current red; current body covers previous body,
        # current low <= previous low, and current high >= previous high.
        bearish_engulf = (
            c1 > o1 and c2 < o2
            and o2 >= c1 and c2 <= o1
            and l2 <= l1 and h2 >= h1
            and body2 > body1
        )
        # Three-candle stars: first candle establishes direction, middle is small,
        # and the final candle must reverse with a meaningful body and close past
        # the first candle's midpoint.
        first_body = abs(ca-oa)
        morning_star = (
            ca < oa and first_body > 0
            and body1 <= 0.5*first_body
            and c2 > o2 and body2 > body1
            and c2 > (oa+ca)/2
        )
        evening_star = (
            ca > oa and first_body > 0
            and body1 <= 0.5*first_body
            and c2 < o2 and body2 > body1
            and c2 < (oa+ca)/2
        )

        # Hammer / Shooting Star: validate wick geometry and require a clear
        # two-step preceding move into the reversal candle.
        candle_range = max(h2-l2, 0.000001)
        upper_wick = h2-max(o2,c2)
        lower_wick = min(o2,c2)-l2
        body_floor = max(body2, 0.000001)
        small_body = 0 < body2 <= 0.35*candle_range
        prior_a_close = float(a["Close"])
        downtrend_before_hammer = prior_a_close > ca > c1
        uptrend_before_shooting_star = prior_a_close < ca < c1
        hammer = (
            small_body
            and lower_wick >= 2*body_floor
            and upper_wick <= body_floor
            and downtrend_before_hammer
        )
        shooting_star = (
            small_body
            and upper_wick >= 2*body_floor
            and lower_wick <= body_floor
            and uptrend_before_shooting_star
        )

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
        # The signal candle's volume must exceed each of the five immediately
        # preceding completed 5-minute candles. Missing volume fails closed.
        previous_five_volumes = pd.to_numeric(candles["Volume"].iloc[-6:-1], errors="coerce")
        signal_volume = pd.to_numeric(pd.Series([last.get("Volume")]), errors="coerce").iloc[0]
        volume_baseline = float(previous_five_volumes.max()) if len(previous_five_volumes) == 5 and previous_five_volumes.notna().all() else None
        volume_multiple = (float(signal_volume) / volume_baseline) if volume_baseline and pd.notna(signal_volume) else None
        base["Volume vs prior 5x"] = round(volume_multiple, 2) if volume_multiple is not None else None
        volume_confirmed = (
            len(previous_five_volumes) == 5
            and previous_five_volumes.notna().all()
            and pd.notna(signal_volume)
            and signal_volume > previous_five_volumes.max()
        )
        base["Signal Name"] = pattern
        if not volume_confirmed:
            base["Signal"] = "FILTERED"
            base["Reason"] = (
                f"{pattern} filtered: latest candle volume is not greater than "
                "each of the previous five completed 5-minute candles, or volume data is missing"
            )
            base["LTP"] = round(c2, 2)
            return base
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
        color: #075c32; background: #d9fbe7; border: 2px solid #16a34a;
        border-radius: 12px; padding: 14px 16px; font-size: 18px;
        font-weight: 800; text-align: left; margin: 10px 0;
        animation: pulse-buy 1.2s infinite;
    }
    .signal-sell {
        color: #991b1b; background: #ffe1e1; border: 2px solid #dc2626;
        border-radius: 12px; padding: 14px 16px; font-size: 18px;
        font-weight: 800; text-align: left; margin: 10px 0;
        animation: pulse-sell 1.2s infinite;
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
    refresh_seconds = st.selectbox("Auto-refresh", [15, 30, 60], index=1,
                                   format_func=lambda x: f"Every {x // 60} minute(s)" if x >= 60 else f"Every {x} seconds")
    if st.button("🔄 Refresh now", use_container_width=True):
        load_history.clear()
        st.rerun()
    st.caption("BUY = bullish reversal for long entry. SELL = bearish reversal for short-selling consideration. Signals are evaluated on the same completed 5-minute candle as Nifty A/D breadth. Volume must exceed each of the prior five candles. Yahoo Finance may be delayed.")

st_autorefresh(interval=refresh_seconds * 1000, key="nifty50_engulfing_refresh")
now = datetime.now(IST)
st.write(f"**Last scan time (IST):** {now.strftime('%d %b %Y, %I:%M:%S %p')} · **Signal timeframe:** 5 minutes")

nifty = get_market_direction(get_nifty_breadth())
index_snapshot = load_nifty_index_snapshot()
st.subheader("Nifty 50 index · Price snapshot")
def metric_text(value, suffix=""):
    return f"{value:,.2f}{suffix}" if value is not None else "—"

def percent_text(value):
    # Four decimal places avoid masking small but real differences between baselines.
    return f"{value:+.4f}%" if value is not None else "—"

price_cols = st.columns(5)
price_cols[0].metric("Previous close", metric_text(index_snapshot["previous_close"]))
price_cols[1].metric("Today's open", metric_text(index_snapshot["today_open"]))
price_cols[2].metric("Last completed 5-min close*", metric_text(index_snapshot["ltp"]))
price_cols[3].metric("Change vs prev. close", percent_text(index_snapshot["change_prev_pct"]))
price_cols[4].metric("Change vs today's open", percent_text(index_snapshot["change_open_pct"]))
st.caption("*This is the latest completed 5-minute Nifty 50 candle close from Yahoo Finance, not a tick-by-tick live quote. Percentage changes are shown to four decimal places to preserve small differences.")

st.subheader("Nifty market direction · Advance/Decline breadth")
breadth = nifty["breadth"]
ratio = breadth["ratio"]
ratio_text = f"{ratio:.2f}" if ratio is not None and ratio != float("inf") else ("∞" if ratio == float("inf") else "—")
cols = st.columns(4)
cols[0].metric("Market direction", nifty["direction"])
cols[1].metric("Advances / Declines", f'{breadth["advances"]} / {breadth["declines"]}')
cols[2].metric("Nifty 50 A/D ratio", ratio_text)
cols[3].metric("Unchanged / Missing", f'{breadth["unchanged"]} / {breadth["missing"]}')
st.caption(f'Market rule: {nifty["reason"]}. Breadth uses the same completed 5-minute candle across at least 40 constituents and is blocked if that candle is over 15 minutes old. Each stock is compared with its most recent completed daily close strictly before today (IST). A/D ratio = advances ÷ declines. Reference candle: {breadth.get("reference_time") or "unavailable"}.')
st.info("Market direction is determined only by synchronized Nifty 50 Advance/Decline breadth. Advances > declines: BUY · LONG setups only. Declines > advances: SELL · SHORT setups only. Mixed, stale, or insufficient breadth blocks both and clears retained signals. Index percentage changes versus previous close/today’s open are display-only context.")


# Scan stocks concurrently so a cold refresh does not wait for 50 serial requests.
with ThreadPoolExecutor(max_workers=8) as executor:
    rows = list(executor.map(
        lambda item: scan_stock(item[0], item[1], nifty["direction"], breadth.get("reference_time")),
        STOCKS,
    ))
result = pd.DataFrame(rows)

# Retain up to three signals across automatic reruns. A new unique signal
# occupies a slot; when full, the oldest retained signal is replaced.
no_data = result[result["Signal"] == "NO DATA"]
eligible = result[
    (result["Signal"].isin(["BUY", "SELL"]))
    & (result["Freshness"] == "FRESH")
].copy()
eligible = eligible.dropna(subset=["Volume vs prior 5x"])

if "retained_signals" not in st.session_state:
    st.session_state.retained_signals = []
if "retained_direction" not in st.session_state:
    st.session_state.retained_direction = nifty["direction"]

direction = nifty["direction"]
if direction not in ("BULLISH", "BEARISH") or direction != st.session_state.retained_direction:
    st.session_state.retained_signals = []
st.session_state.retained_direction = direction

# Process newly detected signals in strongest-relative-volume order.
new_candidates = eligible.sort_values(
    ["Volume vs prior 5x", "Signal Age (min)"],
    ascending=[False, True],
)
known_keys = {item["Signal Key"] for item in st.session_state.retained_signals}
for _, candidate in new_candidates.iterrows():
    signal_key = (
        f'{candidate["Symbol"]}|{candidate["Signal"]}|'
        f'{candidate["Signal Time (IST)"]}'
    )
    if signal_key in known_keys:
        continue
    item = candidate.to_dict()
    item["Signal Key"] = signal_key
    st.session_state.retained_signals.append(item)
    known_keys.add(signal_key)
    if len(st.session_state.retained_signals) > 3:
        st.session_state.retained_signals.pop(0)

top_signals = pd.DataFrame(st.session_state.retained_signals)
if top_signals.empty:
    top_signals = pd.DataFrame(columns=result.columns.tolist() + ["Signal Key"])
top_symbols = set(top_signals["Symbol"].tolist()) if not top_signals.empty else set()

# Current scan table distinguishes new candidates that did not make the
# retained three-card list. Previously retained cards remain in the panel.
for idx, row in result.iterrows():
    if row["Signal"] in ("BUY", "SELL") and row["Symbol"] not in top_symbols:
        result.at[idx, "Signal"] = "FILTERED"
        result.at[idx, "Reason"] = "Not added to the retained three-signal panel"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Nifty 50 stocks", len(STOCKS))
m2.metric("Top BUY signals", int((top_signals["Signal"] == "BUY").sum()))
m3.metric("Top SELL signals", int((top_signals["Signal"] == "SELL").sum()))
m4.metric("No data", len(no_data))

st.subheader("🔔 Top 3 Nifty-aligned reversal signals")
st.caption("Text alerts only · Up to three signals stay visible. Each new unique fresh setup replaces the oldest. Cards clear if Nifty A/D turns mixed, unavailable, or reverses.")
if top_signals.empty:
    st.info("Waiting for a fresh reversal that matches Nifty A/D direction and volume confirmation.")
else:
    for rank, (_, signal) in enumerate(top_signals.iterrows(), start=1):
        is_buy = signal["Signal"] == "BUY"
        css_class = "signal-buy" if is_buy else "signal-sell"
        display_signal = "BUY · LONG" if is_buy else "SELL · SHORT"
        st.markdown(
            f'<div class="{css_class}">'
            f'<div style="font-size:22px">#{rank} &nbsp; {signal["Stock"]} ({signal["Symbol"]})</div>'
            f'<div style="font-size:18px;margin:5px 0">{display_signal} &nbsp;|&nbsp; {signal["Signal Name"]}</div>'
            f'<div style="font-size:17px">ENTRY ₹{signal["Entry"]:,.2f} &nbsp; · &nbsp; STOP ₹{signal["Stop Loss"]:,.2f} &nbsp; · &nbsp; TARGET ₹{signal["Exit / Target (1:2)"]:,.2f}</div>'
            f'<div style="font-size:17px;margin-top:5px">QTY {int(signal["Position Size (shares)"])} shares &nbsp; · &nbsp; Planned risk ₹{signal["Planned Risk (₹)"]:,.0f}</div>'
            f'<div style="font-size:13px;margin-top:4px">Volume {signal["Volume vs prior 5x"]:.2f}× prior-five maximum &nbsp; · &nbsp; Candle {signal["Signal Time (IST)"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

with st.expander("Why other stocks did not qualify"):
    filtered = result[result["Signal"].isin(["FILTERED", "NO DATA", "NO SIGNAL", "STALE", "INVALID SETUP", "POSITION SIZE TOO SMALL"])]
    if filtered.empty:
        st.write("No additional exclusions in this scan.")
    else:
        for _, item in filtered.iterrows():
            st.write(f'• {item["Stock"]} ({item["Symbol"]}): {item["Reason"]}')

with st.expander("Signal rules"):
    st.markdown(
        """
        **Volume confirmation (required for every pattern)**
        - The latest completed 5-minute signal candle's volume must be strictly greater than the volume of each of the five immediately preceding completed 5-minute candles.
        - If volume is missing or does not exceed all five candles, the pattern is filtered.

        **Three reversal patterns in one scanner**
        - Engulfing: latest candle's real body engulfs the previous body, its Low is at or below the previous Low, its High is at or above the previous High, and its real body is larger.
        - Hammer: real body is at most 35% of the candle range, lower wick is at least 2× the body, upper wick is no longer than the body, and the two candles before it show lower closes.
        - Shooting Star: inverse wick structure, with the two candles before it showing higher closes.
        - Morning Star: bearish first candle, middle body no more than half the first body, then a larger bullish third body closing above the first candle's midpoint.
        - Evening Star: inverse of Morning Star, with a larger bearish third body closing below the first candle's midpoint.

        **Nifty direction filter (breadth only; no EMA)**
        - Nifty BULLISH (advances exceed declines): BUY signals only.
        - Nifty BEARISH (declines exceed advances): SELL signals only.
        - Equal advances and declines, or insufficient breadth coverage: no trades are approved.

        **Trade plan**
        - Entry: close of the completed pattern candle.
        - Stop loss: pattern low for BUY or pattern high for SELL.
        - Exit / target: 1:2 risk/reward.
        - Position size: floor(₹2,000 divided by entry-to-stop distance), cash-equity shares.
        - Up to three qualifying signals are retained across automatic refreshes. Each new unique signal replaces the oldest when all three slots are occupied. The retained list resets when Nifty A/D direction changes, becomes mixed, or is unavailable.
        """
    )

st.warning(
    "This scanner uses Yahoo Finance 5-minute intraday candles, which may be delayed, revised or unavailable and are not an exchange-grade real-time feed. "
    "Signals appear only after a 5-minute candle closes; auto-refresh checks for new data but cannot make the data feed real-time. Verify prices with your broker before acting. "
    "The 1:2 target is a calculated level, not a guaranteed outcome. This is a technical screening tool, not investment advice."
)
st.caption("Position size is cash-equity shares: floor(₹2,000 ÷ absolute Entry–SL distance). Planned risk excludes brokerage, taxes, slippage and gap risk. Derivatives require lot-size-aware sizing.")
