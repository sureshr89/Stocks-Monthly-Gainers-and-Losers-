import math

import pandas as pd
from io import StringIO

"""Pure, deterministic logic for the Nifty 50 reversal scanner."""


def detect_reversal_setup(p3, p2, p1, pattern_bar):
    """Return (name, direction, stop, reason) for a completed reversal pattern."""
    def values(row):
        return tuple(float(row[key]) for key in ("Open", "High", "Low", "Close"))

    o_prev, h_prev, l_prev, c_prev = values(p1)
    o_pat, h_pat, l_pat, c_pat = values(pattern_bar)
    o_first, h_first, l_first, c_first = values(p2)
    body_prev, body_pat = abs(c_prev - o_prev), abs(c_pat - o_pat)

    bullish_engulf = (c_prev < o_prev and c_pat > o_pat and o_pat <= c_prev
        and c_pat >= o_prev and l_pat <= l_prev and h_pat >= h_prev
        and body_pat > body_prev)
    bearish_engulf = (c_prev > o_prev and c_pat < o_pat and o_pat >= c_prev
        and c_pat <= o_prev and l_pat <= l_prev and h_pat >= h_prev
        and body_pat > body_prev)

    first_body = abs(c_first - o_first)
    middle_body = body_prev
    morning_star = (c_first < o_first and first_body > 0
        and middle_body <= 0.5 * first_body and c_pat > o_pat
        and body_pat > middle_body and c_pat > (o_first + c_first) / 2)
    evening_star = (c_first > o_first and first_body > 0
        and middle_body <= 0.5 * first_body and c_pat < o_pat
        and body_pat > middle_body and c_pat < (o_first + c_first) / 2)

    candle_range = max(h_pat - l_pat, 0.000001)
    upper_wick = h_pat - max(o_pat, c_pat)
    lower_wick = min(o_pat, c_pat) - l_pat
    small_body = 0 < body_pat <= 0.35 * candle_range
    prior_downtrend = float(p3["Close"]) > float(p2["Close"]) > float(p1["Close"])
    prior_uptrend = float(p3["Close"]) < float(p2["Close"]) < float(p1["Close"])
    hammer = small_body and lower_wick >= 2 * body_pat and upper_wick <= body_pat and prior_downtrend
    shooting_star = small_body and upper_wick >= 2 * body_pat and lower_wick <= body_pat and prior_uptrend

    midpoint = (o_prev + c_prev) / 2
    piercing = (c_prev < o_prev and c_pat > o_pat and o_pat < l_prev
        and c_pat > midpoint and c_pat < o_prev)
    dark_cloud = (c_prev > o_prev and c_pat < o_pat and o_pat > h_prev
        and c_pat < midpoint and c_pat > o_prev)

    # Tweezer levels should be nearly equal; 0.05% tolerance accommodates liquid instruments.
    tweezer_tolerance = max(abs((h_prev + l_prev) / 2) * 0.0005, 0.01)
    tweezer_bottom = (c_prev < o_prev and c_pat > o_pat
        and abs(l_prev - l_pat) <= tweezer_tolerance)
    tweezer_top = (c_prev > o_prev and c_pat < o_pat
        and abs(h_prev - h_pat) <= tweezer_tolerance)

    if bullish_engulf:
        return ("Bullish Engulfing", "BUY", l_pat, "Bullish engulfing; pattern volume confirmation required")
    if bearish_engulf:
        return ("Bearish Engulfing", "SELL", h_pat, "Bearish engulfing; pattern volume confirmation required")
    if morning_star:
        return ("Morning Star", "BUY", min(l_first, l_prev, l_pat), "Morning Star; third-candle volume confirmation required")
    if evening_star:
        return ("Evening Star", "SELL", max(h_first, h_prev, h_pat), "Evening Star; third-candle volume confirmation required")
    if hammer:
        return ("Hammer", "BUY", l_pat, "Hammer after a decline; reversal-candle volume confirmation required")
    if shooting_star:
        return ("Shooting Star", "SELL", h_pat, "Shooting Star after a rise; reversal-candle volume confirmation required")
    if piercing:
        return ("Piercing Line", "BUY", min(l_prev, l_pat), "Piercing Line; second-candle volume confirmation required")
    if dark_cloud:
        return ("Dark Cloud Cover", "SELL", max(h_prev, h_pat), "Dark Cloud Cover; second-candle volume confirmation required")
    if tweezer_bottom:
        return ("Tweezer Bottom", "BUY", min(l_prev, l_pat), "Tweezer Bottom; second-candle volume confirmation required")
    if tweezer_top:
        return ("Tweezer Top", "SELL", max(h_prev, h_pat), "Tweezer Top; second-candle volume confirmation required")
    return None


def confirm_pattern_volume(p2, p1, pattern_bar, pattern_name):
    """Require the key reversal candle to out-volume its preceding pattern candle."""
    key_volume = pattern_bar.get("Volume")
    comparison_volume = p1.get("Volume")
    try:
        key_volume, comparison_volume = float(key_volume), float(comparison_volume)
    except (TypeError, ValueError):
        return False
    return (pd.notna(key_volume) and pd.notna(comparison_volume)
            and key_volume > comparison_volume and comparison_volume >= 0)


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
    return ratio is not None and ratio >= minimum_multiple, ratio


def confirm_immediate_breakout(direction, breakout_close, pattern_high, pattern_low):
    """Only the candle immediately after the pattern can confirm the setup."""
    if direction == "BUY":
        return float(breakout_close) > float(pattern_high)
    if direction == "SELL":
        return float(breakout_close) < float(pattern_low)
    return False


def fetch_constituent_safely(item, previous_close_loader, history_loader, empty_frame_factory):
    """Fetch one constituent and retain a safe, concise provider diagnostic."""
    _, symbol = item
    errors = []
    try:
        previous_close = previous_close_loader(symbol)
    except Exception as exc:
        previous_close = None
        errors.append(f"previous close: {type(exc).__name__}: {str(exc)[:140]}")
    try:
        candles = history_loader(symbol)
        if candles is None:
            candles = empty_frame_factory()
    except Exception as exc:
        candles = empty_frame_factory()
        errors.append(f"candles: {type(exc).__name__}: {str(exc)[:140]}")
    return symbol, previous_close, candles, "; ".join(errors) or None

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



def latest_common_timestamp(frames):
    """Return the latest timestamp shared by every constituent frame."""
    if not frames or any(frame is None or frame.empty for frame in frames):
        return None
    common = set(frames[0].index)
    for frame in frames[1:]:
        common.intersection_update(frame.index)
        if not common:
            return None
    return max(common)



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


def classify_breadth(advances, declines, unchanged, minimum_directional=25, minimum_ratio=1.2):
    """Avoid assigning a strong market bias from a tiny directional minority."""
    directional = int(advances) + int(declines)
    if directional < minimum_directional:
        return "MIXED / SIDEWAYS", "Too few advancing/declining constituents for a reliable breadth bias"
    if advances > declines and advances / max(declines, 1) >= minimum_ratio:
        return "BULLISH", "Broad participation: advances materially exceed declines"
    if declines > advances and declines / max(advances, 1) >= minimum_ratio:
        return "BEARISH", "Broad participation: declines materially exceed advances"
    return "MIXED / SIDEWAYS", "Advances and declines are not sufficiently separated"
