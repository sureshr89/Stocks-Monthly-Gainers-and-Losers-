import pandas as pd
from io import StringIO

"""Pure, deterministic logic for the Nifty 50 reversal scanner."""


def detect_reversal_setup(p3, p2, p1, pattern_bar):
    """Return (name, direction, stop, reason) for a completed pattern, else None."""
    def values(row):
        return tuple(float(row[key]) for key in ("Open", "High", "Low", "Close"))

    o_prev, h_prev, l_prev, c_prev = values(p1)
    o_pat, h_pat, l_pat, c_pat = values(pattern_bar)
    o_first, h_first, l_first, c_first = values(p2)
    body_prev = abs(c_prev - o_prev)
    body_pat = abs(c_pat - o_pat)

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

    first_body = abs(c_first - o_first)
    o_mid, h_mid, l_mid, c_mid = values(p1)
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

    candle_range = max(h_pat - l_pat, 0.000001)
    upper_wick = h_pat - max(o_pat, c_pat)
    lower_wick = min(o_pat, c_pat) - l_pat
    small_body = 0 < body_pat <= 0.35 * candle_range
    prior_downtrend = float(p3["Close"]) > float(p2["Close"]) > float(p1["Close"])
    prior_uptrend = float(p3["Close"]) < float(p2["Close"]) < float(p1["Close"])
    hammer = (
        small_body and lower_wick >= 2 * body_pat
        and upper_wick <= body_pat and prior_downtrend
    )
    shooting_star = (
        small_body and upper_wick >= 2 * body_pat
        and lower_wick <= body_pat and prior_uptrend
    )

    if bullish_engulf:
        return ("Bullish Engulfing", "BUY", l_pat,
                "Strict bullish engulfing; waiting for next-candle breakout")
    if bearish_engulf:
        return ("Bearish Engulfing", "SELL", h_pat,
                "Strict bearish engulfing; waiting for next-candle breakout")
    if morning_star:
        return ("Morning Star", "BUY", min(l_first, l_mid, l_pat),
                "Morning Star; waiting for next-candle breakout")
    if evening_star:
        return ("Evening Star", "SELL", max(h_first, h_mid, h_pat),
                "Evening Star; waiting for next-candle breakout")
    if hammer:
        return ("Hammer", "BUY", l_pat,
                "Hammer after a preceding decline; waiting for next-candle breakout")
    if shooting_star:
        return ("Shooting Star", "SELL", h_pat,
                "Shooting Star after a preceding rise; waiting for next-candle breakout")
    return None


def confirm_immediate_breakout(direction, breakout_close, pattern_high, pattern_low):
    """Only the candle immediately after the pattern can confirm the setup."""
    if direction == "BUY":
        return float(breakout_close) > float(pattern_high)
    if direction == "SELL":
        return float(breakout_close) < float(pattern_low)
    return False


def fetch_constituent_safely(item, previous_close_loader, history_loader, empty_frame_factory):
    """Fetch one constituent without allowing a provider error to abort breadth."""
    _, symbol = item
    try:
        previous_close = previous_close_loader(symbol)
    except Exception:
        previous_close = None
    try:
        candles = history_loader(symbol)
        if candles is None:
            candles = empty_frame_factory()
    except Exception:
        candles = empty_frame_factory()
    return symbol, previous_close, candles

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



def valid_stop_for_direction(direction, entry, stop):
    """A long stop must be below entry; a short stop must be above entry."""
    entry, stop = float(entry), float(stop)
    if direction == "BUY":
        return stop < entry
    if direction == "SELL":
        return stop > entry
    return False
