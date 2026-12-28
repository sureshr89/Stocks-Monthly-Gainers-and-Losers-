from __future__ import annotations

from datetime import datetime, time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(
    page_title="Nifty 100 Reversal Scanner",
    page_icon="📈",
    layout="wide",
)

# Nifty 100 constituents (source list: 24 Dec 2026; verify membership at each index review).
# Yahoo Finance symbols use the .NS suffix.
STOCKS = [
    ("ABB India", "ABB"),
    ("Adani Energy Solutions", "ADANIENSOL"),
    ("Adani Enterprises", "ADANIENT"),
    ("Adani Green Energy", "ADANIGREEN"),
    ("Adani Ports", "ADANIPORTS"),
    ("Adani Power", "ADANIPOWER"),
    ("Ambuja Cements", "AMBUJACEM"),
    ("Apollo Hospitals", "APOLLOHOSP"),
    ("Asian Paints", "ASIANPAINT"),
    ("Avenue Supermarts", "DMART"),
    ("Axis Bank", "AXISBANK"),
    ("Bajaj Auto", "BAJAJ-AUTO"),
    ("Bajaj Finance", "BAJFINANCE"),
    ("Bajaj Finserv", "BAJAJFINSV"),
    ("Bajaj Holdings & Investment", "BAJAJHLDNG"),
    ("Bank of Baroda", "BANKBARODA"),
    ("Bharat Electronics", "BEL"),
    ("Bharat Petroleum", "BPCL"),
    ("Bharti Airtel", "BHARTIARTL"),
    ("Bosch", "BOSCHLTD"),
    ("Britannia Industries", "BRITANNIA"),
    ("BSE", "BSE"),
    ("Canara Bank", "CANBK"),
    ("CG Power", "CGPOWER"),
    ("Cholamandalam Investment", "CHOLAFIN"),
    ("Cipla", "CIPLA"),
    ("Coal India", "COALINDIA"),
    ("Cummins India", "CUMMINSIND"),
    ("Divi's Laboratories", "DIVISLAB"),
    ("DLF", "DLF"),
    ("Dr. Reddy's Laboratories", "DRREDDY"),
    ("Eicher Motors", "EICHERMOT"),
    ("Eternal", "ETERNAL"),
    ("GAIL", "GAIL"),
    ("Godrej Consumer Products", "GODREJCP"),
    ("Grasim Industries", "GRASIM"),
    ("HCL Technologies", "HCLTECH"),
    ("HDFC Asset Management", "HDFCAMC"),
    ("HDFC Bank", "HDFCBANK"),
    ("HDFC Life", "HDFCLIFE"),
    ("Hindalco", "HINDALCO"),
    ("Hindustan Aeronautics", "HAL"),
    ("Hindustan Unilever", "HINDUNILVR"),
    ("Hindustan Zinc", "HINDZINC"),
    ("Hitachi Energy India", "POWERINDIA"),
    ("Hyundai Motor India", "HYUNDAI"),
    ("ICICI Bank", "ICICIBANK"),
    ("Indian Oil Corporation", "IOC"),
    ("Indian Railway Finance Corporation", "IRFC"),
    ("Infosys", "INFY"),
    ("InterGlobe Aviation", "INDIGO"),
    ("ITC", "ITC"),
    ("Jindal Steel", "JINDALSTEL"),
    ("Jio Financial Services", "JIOFIN"),
    ("JSW Steel", "JSWSTEEL"),
    ("Kotak Mahindra Bank", "KOTAKBANK"),
    ("Larsen & Toubro", "LT"),
    ("LTM", "LTM"),
    ("Mahindra & Mahindra", "M&M"),
    ("Maruti Suzuki", "MARUTI"),
    ("Max Healthcare", "MAXHEALTH"),
    ("Mazagon Dock Shipbuilders", "MAZDOCK"),
    ("Muthoot Finance", "MUTHOOTFIN"),
    ("Nestle India", "NESTLEIND"),
    ("NTPC", "NTPC"),
    ("ONGC", "ONGC"),
    ("Pidilite Industries", "PIDILITIND"),
    ("Polycab India", "POLYCAB"),
    ("Power Finance Corporation", "PFC"),
    ("Power Grid", "POWERGRID"),
    ("Punjab National Bank", "PNB"),
    ("Reliance Industries", "RELIANCE"),
    ("Samvardhana Motherson", "MOTHERSON"),
    ("SBI Life Insurance", "SBILIFE"),
    ("Shriram Finance", "SHRIRAMFIN"),
    ("Siemens Energy India", "ENRIN"),
    ("Siemens", "SIEMENS"),
    ("Solar Industries India", "SOLARINDS"),
    ("State Bank of India", "SBIN"),
    ("Sun Pharma", "SUNPHARMA"),
    ("Tata Capital", "TATACAP"),
    ("Tata Consultancy Services", "TCS"),
    ("Tata Consumer Products", "TATACONSUM"),
    ("Tata Motors", "TMCV"),
    ("Tata Motors Passenger Vehicles", "TMPV"),
    ("Tata Power", "TATAPOWER"),
    ("Tata Steel", "TATASTEEL"),
    ("Tech Mahindra", "TECHM"),
    ("Titan", "TITAN"),
    ("Torrent Pharmaceuticals", "TORNTPHARM"),
    ("Trent", "TRENT"),
    ("TVS Motor", "TVSMOTOR"),
    ("UltraTech Cement", "ULTRACEMCO"),
    ("Union Bank of India", "UNIONBANK"),
    ("Varun Beverages", "VBL"),
    ("Vedanta Aluminium Metal", "VAML"),
    ("Vedanta", "VEDL"),
    ("Vodafone Idea", "IDEA"),
    ("Wipro", "WIPRO"),
    ("Zydus Lifesciences", "ZYDUSLIFE"),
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
    """Fetch Nifty 100's previous close, today's open and latest completed 5m close."""
    empty = {"previous_close": None, "today_open": None, "ltp": None,
             "change_prev_pct": None, "change_open_pct": None}
    try:
        ticker = yf.Ticker("^CNX100")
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

    def fetch_constituent(item):
        _, symbol = item
        return symbol, load_previous_close(symbol), load_history(symbol)

    # Bound concurrency to reduce cold-start latency without flooding Yahoo Finance.
    with ThreadPoolExecutor(max_workers=8) as executor:
        constituent_data = list(executor.map(fetch_constituent, STOCKS))

    for symbol, previous_close, candles in constituent_data:
        if previous_close is None or candles.empty:
            missing += 1
            continue
        bar_time = candles.index[-1]
        latest_by_symbol[symbol] = (previous_close, candles)
        timestamp_counts[bar_time] = timestamp_counts.get(bar_time, 0) + 1

    # Never mix constituent prices from different 5-minute intervals.
    common_times = [ts for ts, count in timestamp_counts.items() if count >= 80]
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
    if breadth["coverage"] < 80:
        direction, reason = "UNAVAILABLE", "Insufficient synchronized Nifty 100 breadth coverage (need at least 80 constituents)"
    elif stale:
        direction, reason = "UNAVAILABLE", "Synchronized breadth candle is older than 15 minutes"
    elif a > d:
        direction, reason = "BULLISH", "Nifty 100 advances exceed declines on the same 5-minute candle"
    elif d > a:
        direction, reason = "BEARISH", "Nifty 100 declines exceed advances on the same 5-minute candle"
    else:
        direction, reason = "MIXED / SIDEWAYS", "Nifty 100 advances and declines are equal"
    return {"direction": direction, "breadth": breadth, "reason": reason}

def scan_stock(name: str, symbol: str, nifty_direction: str, breadth_reference_time: str | None = None) -> dict:
    detected_at = datetime.now(IST)
    base = {
        "Stock": name, "Symbol": symbol, "Signal Name": "—", "Signal": "NO SIGNAL",
        "Nifty Direction": nifty_direction, "Reversal": "—", "Freshness": "—",
        "Signal Time (IST)": "—", "Detected At (IST)": detected_at.strftime("%d %b %Y %H:%M:%S"),
        "Signal Age (min)": None, "Entry": None, "Stop Loss": None, "Exit / Target (1:2)": None,
        "Position Size (shares)": 0, "Planned Risk (₹)": 0.0, "Volume vs prior 5x": None, "LTP": None,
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
        # the prior session. All five bars used by the widest pattern/trend
        # lookback and its immediate breakout must belong to today's IST session.
        today = datetime.now(IST).date()
        required_session_bars = candles.iloc[-5:]
        if any(ts.date() != today for ts in required_session_bars.index):
            base["Signal"] = "FILTERED"
            base["Reason"] = "Pattern and breakout candles must all belong to today's IST trading session"
            return base

        # Pattern is always the penultimate completed candle. The latest
        # completed candle is the one and only immediate breakout candle.
        p3, p2, p1, pattern_bar, breakout = [candles.iloc[i] for i in (-5, -4, -3, -2, -1)]
        pattern_time = candles.index[-2]
        signal_time = candles.index[-1] + pd.Timedelta(minutes=5)
        age = max(0.0, (pd.Timestamp.now(tz=IST) - signal_time).total_seconds() / 60)
        base["Signal Time (IST)"] = signal_time.strftime("%d %b %Y %H:%M:%S")
        base["Signal Age (min)"] = round(age, 1)
        base["Freshness"] = "FRESH" if age <= 10 else "STALE"

        def ohlc(row):
            return tuple(map(float, (row["Open"], row["High"], row["Low"], row["Close"])))

        o_prev, h_prev, l_prev, c_prev = ohlc(p1)
        o_pat, h_pat, l_pat, c_pat = ohlc(pattern_bar)
        o_first, h_first, l_first, c_first = ohlc(p2)
        o_mid, h_mid, l_mid, c_mid = ohlc(p1)
        body_prev = abs(c_prev - o_prev)
        body_pat = abs(c_pat - o_pat)

        # Engulfing: pattern candle must reverse the prior candle, engulf its
        # real body and full high/low range, and have a larger real body.
        bullish_engulf = (
            c_prev < o_prev and c_pat > o_pat
            and o_pat <= c_prev and c_pat >= o_prev
            and l_pat <= l_prev and h_pat >= h_prev
            and body_pat > body_prev
        )
        bearish_engulf = (
            c_prev > o_prev and c_pat < o_pat
            and o_pat >= c_prev and c_pat <= o_prev
            and l_pat <= l_prev and h_pat >= h_prev
            and body_pat > body_prev
        )

        # Three-candle stars end on the pattern candle (-2).
        first_body = abs(c_first - o_first)
        morning_star = (
            c_first < o_first and first_body > 0
            and abs(c_mid - o_mid) <= 0.5 * first_body
            and c_pat > o_pat and body_pat > abs(c_mid - o_mid)
            and c_pat > (o_first + c_first) / 2
        )
        evening_star = (
            c_first > o_first and first_body > 0
            and abs(c_mid - o_mid) <= 0.5 * first_body
            and c_pat < o_pat and body_pat > abs(c_mid - o_mid)
            and c_pat < (o_first + c_first) / 2
        )

        # Hammer / Shooting Star geometry on the pattern candle.
        pattern_range = max(h_pat - l_pat, 0.000001)
        upper_wick = h_pat - max(o_pat, c_pat)
        lower_wick = min(o_pat, c_pat) - l_pat
        small_body = 0 < body_pat <= 0.35 * pattern_range
        preceding_close_1 = float(p3["Close"])
        preceding_close_2 = float(p2["Close"])
        preceding_close_3 = float(p1["Close"])
        prior_downtrend = preceding_close_1 > preceding_close_2 > preceding_close_3
        prior_uptrend = preceding_close_1 < preceding_close_2 < preceding_close_3
        hammer = (
            small_body and lower_wick >= 2 * body_pat
            and upper_wick <= body_pat and prior_downtrend
        )
        shooting_star = (
            small_body and upper_wick >= 2 * body_pat
            and lower_wick <= body_pat and prior_uptrend
        )

        setup = None
        if bullish_engulf:
            setup = ("Bullish Engulfing", "BUY", l_pat, "Strict bullish engulfing; waiting for next-candle breakout")
        elif bearish_engulf:
            setup = ("Bearish Engulfing", "SELL", h_pat, "Strict bearish engulfing; waiting for next-candle breakout")
        elif morning_star:
            setup = ("Morning Star", "BUY", min(l_first, l_mid, l_pat), "Morning Star; waiting for next-candle breakout")
        elif evening_star:
            setup = ("Evening Star", "SELL", max(h_first, h_mid, h_pat), "Evening Star; waiting for next-candle breakout")
        elif hammer:
            setup = ("Hammer", "BUY", l_pat, "Hammer after a preceding decline; waiting for next-candle breakout")
        elif shooting_star:
            setup = ("Shooting Star", "SELL", h_pat, "Shooting Star after a preceding rise; waiting for next-candle breakout")

        breakout_close = float(breakout["Close"])
        base["LTP"] = round(breakout_close, 2)
        if setup is None:
            return base

        pattern, direction, stop, reason = setup
        base["Signal Name"] = pattern
        base["Reversal"] = "Bullish reversal" if direction == "BUY" else "Bearish reversal"

        # Breakout is mandatory on the immediately following completed candle.
        breakout_confirmed = (
            breakout_close > h_pat if direction == "BUY"
            else breakout_close < l_pat
        )
        if not breakout_confirmed:
            base["Signal"] = "FILTERED"
            base["Reason"] = (
                f"{pattern} detected on {pattern_time.strftime('%H:%M')} but next completed "
                f"candle did not close {'above pattern high' if direction == 'BUY' else 'below pattern low'}"
            )
            return base

        # Session VWAP uses typical price (HLC/3) weighted by traded volume,
        # from this stock's first completed 5-minute candle of today's IST session.
        today = datetime.now(IST).date()
        today_candles = candles[[ts.date() == today for ts in candles.index]].copy()
        if today_candles.empty:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: today's candles for VWAP are unavailable"
            return base
        session_volume = pd.to_numeric(today_candles["Volume"], errors="coerce")
        if session_volume.isna().any() or (session_volume < 0).any() or session_volume.sum() <= 0:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: valid session volume for VWAP is unavailable"
            return base
        typical_price = (today_candles["High"] + today_candles["Low"] + today_candles["Close"]) / 3
        session_vwap = float((typical_price * session_volume).sum() / session_volume.sum())
        vwap_ok = breakout_close > session_vwap if direction == "BUY" else breakout_close < session_vwap
        if not vwap_ok:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: close is not {'above' if direction == 'BUY' else 'below'} today's session VWAP"
            return base

        # EMA 9 is calculated using completed 5-minute closes, including breakout.
        ema9 = candles["Close"].ewm(span=9, adjust=False).mean().iloc[-1]
        if pd.isna(ema9):
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: EMA 9 unavailable"
            return base
        ema_ok = breakout_close > float(ema9) if direction == "BUY" else breakout_close < float(ema9)
        if not ema_ok:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: close is not {'above' if direction == 'BUY' else 'below'} 5-minute EMA 9"
            return base

        # Use the first completed 5-minute candle of this stock's current IST session.
        if today_candles.empty:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: today's stock opening candle is unavailable"
            return base
        stock_today_open = float(today_candles["Open"].iloc[0])
        open_ok = breakout_close > stock_today_open if direction == "BUY" else breakout_close < stock_today_open
        if not open_ok:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: close is not {'above' if direction == 'BUY' else 'below'} this stock's today's open"
            return base

        # Breakout volume must exceed each of the five candles immediately before it.
        prior_volumes = pd.to_numeric(candles["Volume"].iloc[-6:-1], errors="coerce")
        breakout_volume = pd.to_numeric(pd.Series([breakout.get("Volume")]), errors="coerce").iloc[0]
        volume_baseline = (
            float(prior_volumes.max())
            if len(prior_volumes) == 5 and prior_volumes.notna().all()
            else None
        )
        volume_multiple = (
            float(breakout_volume) / volume_baseline
            if volume_baseline is not None and volume_baseline > 0 and pd.notna(breakout_volume)
            else None
        )
        base["Volume vs prior 5x"] = round(volume_multiple, 2) if volume_multiple is not None else None
        volume_ok = (
            len(prior_volumes) == 5 and prior_volumes.notna().all()
            and pd.notna(breakout_volume) and breakout_volume > prior_volumes.max()
        )
        if not volume_ok:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: breakout volume must exceed each of the previous five completed candles"
            return base

        allowed_direction = "BULLISH" if direction == "BUY" else "BEARISH"
        if nifty_direction != allowed_direction:
            base["Signal"] = "FILTERED"
            base["Reason"] = f"{pattern} breakout rejected: Nifty is {nifty_direction}; only {allowed_direction} aligned signals are allowed"
            return base

        entry = breakout_close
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

st.title("📈 Nifty 100 Live 5-Minute Reversal Scanner")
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

st_autorefresh(interval=refresh_seconds * 1000, key="nifty100_reversal_refresh")
now = datetime.now(IST)
st.write(f"**Last scan time (IST):** {now.strftime('%d %b %Y, %I:%M:%S %p')} · **Signal timeframe:** 5 minutes")

nifty = get_market_direction(get_nifty_breadth())
index_snapshot = load_nifty_index_snapshot()
st.subheader("Nifty 100 index · Price snapshot")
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
st.caption("*This is the latest completed 5-minute Nifty 100 candle close from Yahoo Finance, not a tick-by-tick live quote. Percentage changes are shown to four decimal places to preserve small differences.")

st.subheader("Nifty market direction · Advance/Decline breadth")
breadth = nifty["breadth"]
ratio = breadth["ratio"]
ratio_text = f"{ratio:.2f}" if ratio is not None and ratio != float("inf") else ("∞" if ratio == float("inf") else "—")
cols = st.columns(4)
cols[0].metric("Market direction", nifty["direction"])
cols[1].metric("Advances / Declines", f'{breadth["advances"]} / {breadth["declines"]}')
cols[2].metric("Nifty 100 A/D ratio", ratio_text)
cols[3].metric("Unchanged / Missing", f'{breadth["unchanged"]} / {breadth["missing"]}')
st.caption(f'Market rule: {nifty["reason"]}. Breadth uses the same completed 5-minute candle across at least 80 constituents and is blocked if that candle is over 15 minutes old. Each stock is compared with its most recent completed daily close strictly before today (IST). A/D ratio = advances ÷ declines. Reference candle: {breadth.get("reference_time") or "unavailable"}.')
st.info("Market direction is determined only by synchronized Nifty 100 Advance/Decline breadth. Advances > declines: BUY · LONG setups only. Declines > advances: SELL · SHORT setups only. Mixed, stale, or insufficient breadth blocks both and clears retained signals. Index percentage changes versus previous close/today’s open are display-only context.")


# Scan stocks concurrently with bounded workers; breadth requests are also bounded.
with ThreadPoolExecutor(max_workers=8) as executor:
    rows = list(executor.map(
        lambda item: scan_stock(item[0], item[1], nifty["direction"], breadth.get("reference_time")),
        STOCKS,
    ))
result = pd.DataFrame(rows)

# Retain only signals whose actual candle-close age is within the 10-minute
# freshness window. Re-rank retained and newly detected candidates together.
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
        -(float(item.get("Volume vs prior 5x") or 0)),
        float(item.get("Signal Age (min)") or 0),
    ),
)
st.session_state.retained_signals = ranked_signals[:3]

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
m1.metric("Nifty 100 stocks", len(STOCKS))
m2.metric("Top BUY signals", int((top_signals["Signal"] == "BUY").sum()))
m3.metric("Top SELL signals", int((top_signals["Signal"] == "SELL").sum()))
m4.metric("No data", len(no_data))

st.subheader("🔔 Top 3 Nifty-aligned reversal signals")
st.caption("Text alerts only · Up to three fresh signals are ranked by relative volume (then recency). Cards expire after 10 minutes and clear if Nifty A/D turns mixed, unavailable, or reverses.")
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
        **Pattern detection (completed 5-minute candles only)**
        - Bullish / Bearish Engulfing: reversal candle must engulf the previous real body and full high/low range, with a larger real body.
        - Hammer / Shooting Star: body at most 35% of range; reversal wick at least 2× body; opposite wick no longer than body; preceding closes must show the relevant trend.
        - Morning / Evening Star: directional first candle, middle body no more than half the first body, then a larger reversal candle closing beyond the first candle's midpoint.

        **Mandatory next-candle breakout**
        - Pattern must form on the penultimate completed candle; the immediately following completed candle is the breakout candle.
        - BUY only if breakout candle closes strictly above pattern high. SELL only if it closes strictly below pattern low. No breakout means no signal.

        **Breakout filters (all mandatory)**
        - BUY breakout close above 5-minute EMA 9, today's session VWAP, and this stock's own first completed candle open.
        - SELL breakout close below 5-minute EMA 9, today's session VWAP, and this stock's own first completed candle open.
        - Session VWAP = cumulative (HLC/3 × volume) ÷ cumulative volume, using this stock's completed 5-minute candles from today's IST session. Missing/invalid session volume fails closed.
        - Breakout candle volume must be strictly greater than each of the five immediately preceding completed 5-minute candles. Missing volume fails closed.
        - Nifty breadth: advances > declines permits BUY only; declines > advances permits SELL only. Equal, stale or fewer than 80 synchronized constituents blocks both.

        **Trade plan**
        - Entry: breakout candle close.
        - Stop loss: pattern candle low for BUY / pattern candle high for SELL; Morning / Evening Star uses the full three-candle pattern range.
        - Target: 1:2 risk/reward.
        - Position size: floor(₹2,000 divided by absolute entry-to-stop distance), whole cash-equity shares.
        - Up to three fresh signals are retained; the list clears if Nifty direction changes, becomes mixed or unavailable.
        """
    )

st.warning(
    "This scanner uses Yahoo Finance 5-minute intraday candles, which may be delayed, revised or unavailable and are not an exchange-grade real-time feed. "
    "Signals appear only after a 5-minute candle closes; auto-refresh checks for new data but cannot make the data feed real-time. Verify prices with your broker before acting. "
    "The 1:2 target is a calculated level, not a guaranteed outcome. This is a technical screening tool, not investment advice."
)
st.caption("Position size is cash-equity shares: floor(₹2,000 ÷ absolute Entry–SL distance). Planned risk excludes brokerage, taxes, slippage and gap risk. Derivatives require lot-size-aware sizing.")
