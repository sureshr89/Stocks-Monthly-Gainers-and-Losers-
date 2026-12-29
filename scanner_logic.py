import math

import pandas as pd
from io import StringIO

"""Pure, deterministic logic for the Nifty 50 reversal scanner."""


def detect_reversal_setup(p3, p2, p1, pattern_bar):
    """Return a confirmed candidate from four context candles and the pattern candle.

    The caller must still validate pattern volume and the immediately following
    breakout candle. Pattern definitions intentionally use OHLC bodies/wicks,
    trend context and explicit invalid-data guards.
    """
    def values(row):
        result = tuple(float(row[key]) for key in ("Open", "High", "Low", "Close"))
        if not all(math.isfinite(value) and value > 0 for value in result):
            raise ValueError("Non-finite or non-positive OHLC value")
        o, h, l, close = result
        if h < max(o, close) or l > min(o, close) or h < l:
            raise ValueError("Invalid OHLC candle")
        return result

    o3, h3, l3, c3 = values(p3)
    o2, h2, l2, c2 = values(p2)
    o1, h1, l1, c1 = values(p1)
    op, hp, lp, cp = values(pattern_bar)

    body1 = abs(c1 - o1)
    bodyp = abs(cp - op)
    range1 = h1 - l1
    rangep = hp - lp
    if min(range1, rangep) <= 0:
        return None

    # Require a visible short-term move into the reversal. The two most recent
    # closes establish direction; the older close prevents one-bar noise.
    prior_downtrend = c3 > c2 and c2 > c1
    prior_uptrend = c3 < c2 and c2 < c1
    bullish = cp > op
    bearish = cp < op

    # Engulfing is defined by the real body, not by the shadows. Requiring the
    # entire high/low range to engulf made valid engulfing candles disappear.
    bullish_engulf = (
        prior_downtrend and c1 < o1 and bullish
        and op <= c1 and cp >= o1 and bodyp > body1
    )
    bearish_engulf = (
        prior_uptrend and c1 > o1 and bearish
        and op >= c1 and cp <= o1 and bodyp > body1
    )

    # Three-candle stars: long first candle, small middle real body, and a
    # decisive third candle closing through the first candle's midpoint.
    first_body = abs(c2 - o2)
    middle_body = body1
    morning_star = (
        prior_downtrend and c2 < o2 and first_body > 0
        and middle_body <= 0.5 * first_body
        and bullish and bodyp > middle_body
        and cp > (o2 + c2) / 2
    )
    evening_star = (
        prior_uptrend and c2 > o2 and first_body > 0
        and middle_body <= 0.5 * first_body
        and bearish and bodyp > middle_body
        and cp < (o2 + c2) / 2
    )

    upper_wick = hp - max(op, cp)
    lower_wick = min(op, cp) - lp
    small_body = bodyp > 0 and bodyp <= 0.35 * rangep
    hammer = (
        prior_downtrend and small_body and lower_wick >= 2 * bodyp
        and upper_wick <= bodyp
    )
    shooting_star = (
        prior_uptrend and small_body and upper_wick >= 2 * bodyp
        and lower_wick <= bodyp
    )

    midpoint = (o1 + c1) / 2
    piercing = (
        prior_downtrend and c1 < o1 and bullish and op < l1
        and cp > midpoint and cp < o1
    )
    dark_cloud = (
        prior_uptrend and c1 > o1 and bearish and op > h1
        and cp < midpoint and cp > o1
    )

    # Tweezer highs/lows must be nearly equal relative to instrument price,
    # and both candles must have opposite colours in the prior trend.
    tolerance = max(abs((h1 + l1) / 2) * 0.0002, 0.01)
    tweezer_bottom = (
        prior_downtrend and c1 < o1 and bullish
        and abs(l1 - lp) <= tolerance
    )
    tweezer_top = (
        prior_uptrend and c1 > o1 and bearish
        and abs(h1 - hp) <= tolerance
    )

    # Prefer the most structurally specific matching setup.
    if bullish_engulf:
        return ("Bullish Engulfing", "BUY", lp, "Bullish engulfing; pattern volume confirmation required")
    if bearish_engulf:
        return ("Bearish Engulfing", "SELL", hp, "Bearish engulfing; pattern volume confirmation required")
    if morning_star:
        return ("Morning Star", "BUY", min(l2, l1, lp), "Morning Star; third-candle volume confirmation required")
    if evening_star:
        return ("Evening Star", "SELL", max(h2, h1, hp), "Evening Star; third-candle volume confirmation required")
    if hammer:
        return ("Hammer", "BUY", lp, "Hammer after a decline; reversal-candle volume confirmation required")
    if shooting_star:
        return ("Shooting Star", "SELL", hp, "Shooting Star after a rise; reversal-candle volume confirmation required")
    if piercing:
        return ("Piercing Line", "BUY", min(l1, lp), "Piercing Line; second-candle volume confirmation required")
    if dark_cloud:
        return ("Dark Cloud Cover", "SELL", max(h1, hp), "Dark Cloud Cover; second-candle volume confirmation required")
    if tweezer_bottom:
        return ("Tweezer Bottom", "BUY", min(l1, lp), "Tweezer Bottom; second-candle volume confirmation required")
    if tweezer_top:
        return ("Tweezer Top", "SELL", max(h1, hp), "Tweezer Top; second-candle volume confirmation required")
    return None


def breakout_volume_ratio(prior_volumes, breakout_volume):
    """Return breakout volume divided by the prior-five mean; None when data is invalid."""
    try:
        values = pd.to_numeric(pd.Series(prior_volumes), errors="coerce")
        current = float(breakout_volume)
    except (TypeError, ValueError):
        return None
    if len(values) != 5 or values.isna().any() or not math.isfinite(current):
        return None
    numeric = [float(value) for value in values]
    if any(not math.isfinite(value) or value < 0 for value in numeric):
        return None
    average = sum(numeric) / 5
    if average <= 0 or current < 0:
        return None
    return current / average


def confirm_breakout_volume(prior_volumes, breakout_volume, minimum_multiple=1.75):
    """Require breakout volume to reach the configured multiple of the prior-five mean."""
    ratio = breakout_volume_ratio(prior_volumes, breakout_volume)
    return ratio is not None and ratio > minimum_multiple, ratio


def confirm_either_volume(pattern_volume_ok, breakout_volume_ok):
    """Pass volume confirmation when either the reversal or breakout candle qualifies."""
    return bool(pattern_volume_ok or breakout_volume_ok)



def market_direction_allows_signal(signal_direction, market_direction):
    """Allow stock signals only when they agree with the NIFTY 50 direction."""
    return ((signal_direction == "BUY" and market_direction == "BULLISH") or (signal_direction == "SELL" and market_direction == "BEARISH"))

def confirm_immediate_breakout(direction, breakout_close, pattern_close):
    """Confirm only when the next completed candle closes strictly beyond the reversal candle close.

    Invalid, missing, non-finite or non-positive prices fail closed.
    """
    try:
        breakout_close, pattern_close = float(breakout_close), float(pattern_close)
    except (TypeError, ValueError, OverflowError):
        return False
    if not all(math.isfinite(value) and value > 0 for value in (breakout_close, pattern_close)):
        return False
    if direction == "BUY":
        return breakout_close > pattern_close
    if direction == "SELL":
        return breakout_close < pattern_close
    return False



def parse_constituents_csv(csv_text):
    """Parse NSE Indices constituent CSV into (company name, symbol) pairs."""
    frame = pd.read_csv(StringIO(csv_text))
    columns = {str(c).strip().lower(): c for c in frame.columns}
    symbol_col = columns.get("symbol")
    name_col = columns.get("company name") or columns.get("company")
    if symbol_col is None or name_col is None:
        raise ValueError("CSV must contain Company Name and Symbol columns")
    pairs, seen = [], set()
    for _, row in frame[[name_col, symbol_col]].dropna().iterrows():
        name = str(row[name_col]).strip()
        symbol = str(row[symbol_col]).strip().upper()
        if name and symbol and symbol not in seen:
            pairs.append((name, symbol))
            seen.add(symbol)
    return pairs




def validate_ohlcv(frame):
    """Reject malformed OHLCV bars before signal detection."""
    required = ("Open", "High", "Low", "Close", "Volume")
    if frame is None or frame.empty or any(c not in frame.columns for c in required):
        return False
    data = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
    if data.isna().any().any() or not data.index.is_unique:
        return False
    prices = data[["Open", "High", "Low", "Close"]]
    if (prices <= 0).any().any() or (data["Volume"] < 0).any():
        return False
    if (data["High"] < data["Low"]).any():
        return False
    if (data["High"] < prices[["Open", "Close"]].max(axis=1)).any():
        return False
    if (data["Low"] > prices[["Open", "Close"]].min(axis=1)).any():
        return False
    return True


def valid_stop_for_direction(direction, entry, stop):
    """A long stop must be below entry; a short stop must be above entry."""
    entry, stop = float(entry), float(stop)
    if direction == "BUY":
        return stop < entry
    if direction == "SELL":
        return stop > entry
    return False



def has_consecutive_bars(index, minutes):
    """True only when timestamps are unique and every adjacent bar is contiguous."""
    if index is None or len(index) < 2 or not index.is_unique:
        return False
    ordered = pd.DatetimeIndex(index).sort_values()
    expected = pd.Timedelta(minutes=minutes)
    return all((ordered[i] - ordered[i - 1]) == expected for i in range(1, len(ordered)))





def aggregate_completed_15m_candles(candles):
    """Aggregate only complete, contiguous 3-bar MCX 5-minute groups into 15-minute OHLCV bars.

    Session buckets are anchored at 09:00 IST. Partial groups and groups with
    missing/duplicate 5-minute bars are discarded rather than guessed.
    """
    required = ("Open", "High", "Low", "Close", "Volume")
    if candles is None or candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        return pd.DataFrame(columns=list(required))
    if any(column not in candles.columns for column in required) or not candles.index.is_unique:
        return pd.DataFrame(columns=list(required))
    data = candles.loc[:, required].copy().sort_index()
    rows = []
    for day in sorted(set(data.index.date)):
        session_open = pd.Timestamp(day).tz_localize(data.index.tz) + pd.Timedelta(hours=9)
        session_close = session_open + pd.Timedelta(hours=12, minutes=30)
        day_data = data[(data.index >= session_open) & (data.index < session_close)]
        buckets = {}
        for timestamp, row in day_data.iterrows():
            elapsed = timestamp - session_open
            bucket_number = int(elapsed.total_seconds() // 900)
            bucket_start = session_open + pd.Timedelta(minutes=15 * bucket_number)
            buckets.setdefault(bucket_start, []).append((timestamp, row))
        for bucket_start, members in buckets.items():
            expected = [bucket_start + pd.Timedelta(minutes=offset) for offset in (0, 5, 10)]
            if [timestamp for timestamp, _ in members] != expected:
                continue
            frame = pd.DataFrame([row for _, row in members])
            rows.append({
                "Timestamp": bucket_start,
                "Open": float(frame["Open"].iloc[0]),
                "High": float(frame["High"].max()),
                "Low": float(frame["Low"].min()),
                "Close": float(frame["Close"].iloc[-1]),
                "Volume": float(frame["Volume"].sum()),
            })
    if not rows:
        return pd.DataFrame(columns=list(required))
    result = pd.DataFrame(rows).set_index("Timestamp").sort_index()
    return result.loc[:, required]

def validate_ohlc(frame):
    """Validate index OHLC candles without requiring a volume column."""
    required = ("Open", "High", "Low", "Close")
    if frame is None or frame.empty or any(column not in frame.columns for column in required):
        return False
    values = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or not values.index.is_unique:
        return False
    if (values <= 0).any().any():
        return False
    if (values["High"] < values[["Open", "Close"]].max(axis=1)).any():
        return False
    if (values["Low"] > values[["Open", "Close"]].min(axis=1)).any():
        return False
    if (values["High"] < values["Low"]).any():
        return False
    return True



def classify_index_direction(ltp, day_open):
    """Classify direction using LTP versus today's session open only."""
    try:
        ltp, day_open = map(float, (ltp, day_open))
    except (TypeError, ValueError):
        return "UNAVAILABLE"
    if not all(math.isfinite(value) and value > 0 for value in (ltp, day_open)):
        return "UNAVAILABLE"
    if ltp > day_open:
        return "BULLISH"
    if ltp < day_open:
        return "BEARISH"
    return "MIXED"
