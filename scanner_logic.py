import math

import pandas as pd
from io import StringIO

"""Pure, deterministic logic for the Nifty 50 reversal scanner."""


def detect_reversal_setup(p3, p2, p1, pattern_bar):
    """Return a reversal candidate from four context candles and the completed pattern candle.

    The caller validates only the reversal candle's volume where available.
    No following candle is needed. Pattern definitions use OHLC bodies/wicks,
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
        return ("Bullish Engulfing", "BUY", lp, "Bullish engulfing; reversal-candle volume confirmation required")
    if bearish_engulf:
        return ("Bearish Engulfing", "SELL", hp, "Bearish engulfing; reversal-candle volume confirmation required")
    if morning_star:
        return ("Morning Star", "BUY", min(l2, l1, lp), "Morning Star; reversal-candle volume confirmation required")
    if evening_star:
        return ("Evening Star", "SELL", max(h2, h1, hp), "Evening Star; reversal-candle volume confirmation required")
    if hammer:
        return ("Hammer", "BUY", lp, "Hammer after a decline; reversal-candle volume confirmation required")
    if shooting_star:
        return ("Shooting Star", "SELL", hp, "Shooting Star after a rise; reversal-candle volume confirmation required")
    if piercing:
        return ("Piercing Line", "BUY", min(l1, lp), "Piercing Line; reversal-candle volume confirmation required")
    if dark_cloud:
        return ("Dark Cloud Cover", "SELL", max(h1, hp), "Dark Cloud Cover; reversal-candle volume confirmation required")
    if tweezer_bottom:
        return ("Tweezer Bottom", "BUY", min(l1, lp), "Tweezer Bottom; reversal-candle volume confirmation required")
    if tweezer_top:
        return ("Tweezer Top", "SELL", max(h1, hp), "Tweezer Top; reversal-candle volume confirmation required")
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


def select_next_mcx_option_expiry(expiries, today):
    """Return the nearest listed expiry strictly after today; never use today's expiry."""
    eligible = []
    for expiry_value in expiries or []:
        expiry_date = pd.to_datetime(expiry_value, errors="coerce")
        if pd.notna(expiry_date) and expiry_date.date() > today:
            eligible.append((expiry_date.date(), str(expiry_value)))
    return min(eligible)[1] if eligible else None


def select_mcx_option_contract(chain, spot_direction):
    """Rank liquid ATM/ITM MCX options; expiry eligibility is checked by caller."""
    if not isinstance(chain, dict) or not isinstance(chain.get("oc"), dict):
        return None
    try:
        underlying = float(chain.get("last_price"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(underlying) or underlying <= 0:
        return None
    option_type = "CE" if spot_direction == "BUY" else "PE" if spot_direction == "SELL" else None
    if option_type is None:
        return None
    candidates = []
    for strike_text, sides in chain["oc"].items():
        try:
            strike = float(strike_text)
        except (TypeError, ValueError):
            continue
        if option_type == "CE" and strike > underlying:
            continue
        if option_type == "PE" and strike < underlying:
            continue
        if abs(strike - underlying) / underlying > 0.02:
            continue
        option = (sides or {}).get(option_type.lower())
        if not isinstance(option, dict):
            continue
        greeks = option.get("greeks") or {}
        try:
            premium = float(option.get("last_price"))
            bid = float(option.get("top_bid_price"))
            ask = float(option.get("top_ask_price"))
            volume, oi = int(option.get("volume") or 0), int(option.get("oi") or 0)
            bid_qty = int(option.get("top_bid_quantity") or 0)
            ask_qty = int(option.get("top_ask_quantity") or 0)
            delta, theta = float(greeks.get("delta")), float(greeks.get("theta"))
            iv = float(option.get("implied_volatility"))
            security_id = str(option.get("security_id") or "")
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (premium, bid, ask, delta, theta, iv)):
            continue
        if not security_id or premium <= 0 or bid <= 0 or ask < bid:
            continue
        if volume <= 0 or oi <= 0 or bid_qty <= 0 or ask_qty <= 0:
            continue
        spread_pct = (ask - bid) / ((ask + bid) / 2) * 100
        decay_pct = abs(theta) / premium * 100
        if spread_pct > 2.0 or decay_pct > 2.0:
            continue
        if option_type == "CE" and not (0.50 <= delta <= 0.80):
            continue
        if option_type == "PE" and not (-0.80 <= delta <= -0.50):
            continue
        score = (
            abs(abs(delta) - 0.65) * 3.0 + decay_pct * 1.5
            + spread_pct * 1.5 + iv * 0.01
            - math.log1p(volume) * 0.08 - math.log1p(oi) * 0.04
        )
        candidates.append({
            "security_id": security_id, "strike": strike, "option_type": option_type,
            "delta": delta, "theta": theta, "iv": iv, "volume": volume,
            "oi": oi, "spread_pct": spread_pct, "score": score,
        })
    return min(candidates, key=lambda item: item["score"]) if candidates else None


def diagnose_mcx_option_rejections(chain, spot_direction):
    """Summarize why near-ATM/ITM options fail the selector's gates."""
    counts = {"outside ATM/ITM range": 0, "missing/invalid quote or Greeks": 0,
              "liquidity/quotes": 0, "spread or Theta": 0, "Delta": 0}
    if not isinstance(chain, dict) or not isinstance(chain.get("oc"), dict):
        return counts
    try:
        underlying = float(chain.get("last_price"))
    except (TypeError, ValueError):
        return counts
    option_type = "CE" if spot_direction == "BUY" else "PE" if spot_direction == "SELL" else None
    if not option_type or not math.isfinite(underlying) or underlying <= 0:
        return counts
    for strike_text, sides in chain["oc"].items():
        try:
            strike = float(strike_text)
        except (TypeError, ValueError):
            counts["missing/invalid quote or Greeks"] += 1
            continue
        itm = strike <= underlying if option_type == "CE" else strike >= underlying
        if not itm or abs(strike - underlying) / underlying > 0.02:
            counts["outside ATM/ITM range"] += 1
            continue
        option = (sides or {}).get(option_type.lower())
        if not isinstance(option, dict):
            counts["missing/invalid quote or Greeks"] += 1
            continue
        greeks = option.get("greeks") or {}
        try:
            premium, bid, ask = (float(option.get(k)) for k in ("last_price", "top_bid_price", "top_ask_price"))
            volume, oi = int(option.get("volume") or 0), int(option.get("oi") or 0)
            bid_qty, ask_qty = int(option.get("top_bid_quantity") or 0), int(option.get("top_ask_quantity") or 0)
            delta, theta = float(greeks.get("delta")), float(greeks.get("theta"))
            iv, security_id = float(option.get("implied_volatility")), str(option.get("security_id") or "")
        except (TypeError, ValueError):
            counts["missing/invalid quote or Greeks"] += 1
            continue
        values = (premium, bid, ask, delta, theta, iv)
        if not all(math.isfinite(v) for v in values) or not security_id or premium <= 0 or bid <= 0 or ask < bid:
            counts["missing/invalid quote or Greeks"] += 1
            continue
        if volume <= 0 or oi <= 0 or bid_qty <= 0 or ask_qty <= 0:
            counts["liquidity/quotes"] += 1
            continue
        spread = (ask - bid) / ((ask + bid) / 2) * 100
        decay = abs(theta) / premium * 100
        if spread > 2.0 or decay > 2.0:
            counts["spread or Theta"] += 1
            continue
        if (option_type == "CE" and not 0.50 <= delta <= 0.80) or (option_type == "PE" and not -0.80 <= delta <= -0.50):
            counts["Delta"] += 1
    return counts


def calculate_option_position_size(entry, stop, lot_size, risk_budget=2000):
    """Return whole lots, quantity and one-lot planned risk under a fixed risk budget."""
    try:
        entry, stop, lot_size, risk_budget = map(float, (entry, stop, lot_size, risk_budget))
    except (TypeError, ValueError):
        return 0, 0, None
    if not all(math.isfinite(v) for v in (entry, stop, lot_size, risk_budget)):
        return 0, 0, None
    if entry <= stop or lot_size <= 0 or risk_budget <= 0:
        return 0, 0, None
    one_lot_risk = (entry - stop) * lot_size
    lots = int(risk_budget // one_lot_risk) if one_lot_risk > 0 else 0
    return lots, lots * int(lot_size), one_lot_risk


def market_direction_allows_signal(signal_direction, market_direction):
    """Allow stock signals only when they agree with the NIFTY 50 direction."""
    return ((signal_direction == "BUY" and market_direction == "BULLISH") or (signal_direction == "SELL" and market_direction == "BEARISH"))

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
