"""Pure, deterministic logic for the Nifty 50 reversal scanner."""

import csv
import math
from io import StringIO

import pandas as pd

def detect_reversal_setup(p3, p2, p1, pattern_bar):
    """Detect only six directional reversals across three requested pattern families."""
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
    body1, body2, bodyp = abs(c1-o1), abs(c2-o2), abs(cp-op)
    range1, range2, rangep = h1-l1, h2-l2, hp-lp
    if min(range1, range2, rangep) <= 0:
        return None

    prior_downtrend, prior_uptrend = c3 > c2 > c1, c3 < c2 < c1
    bullish_previous, bearish_previous = c1 > o1, c1 < o1
    bullish, bearish = cp > op, cp < op
    close_position = (cp-lp) / rangep

    bullish_engulf = (
        prior_downtrend and bearish_previous and bullish and body1 > 0
        and op <= c1 and cp >= o1 and bodyp >= 1.2 * body1
        and bodyp / rangep >= 0.50 and close_position >= 0.80
    )
    bearish_engulf = (
        prior_uptrend and bullish_previous and bearish and body1 > 0
        and op >= c1 and cp <= o1 and bodyp >= 1.2 * body1
        and bodyp / rangep >= 0.50 and close_position <= 0.20
    )
    morning_star = (
        prior_downtrend and c2 < o2 and body2 >= 0.50 * range2
        and body1 <= 0.50 * body2 and bullish
        and cp > (o2+c2)/2 and close_position >= 0.60
    )
    evening_star = (
        prior_uptrend and c2 > o2 and body2 >= 0.50 * range2
        and body1 <= 0.50 * body2 and bearish
        and cp < (o2+c2)/2 and close_position <= 0.40
    )
    upper_wick, lower_wick = hp - max(op, cp), min(op, cp) - lp
    small_body = bodyp > 0 and bodyp <= rangep / 3
    hammer = prior_downtrend and small_body and lower_wick >= 2 * bodyp and upper_wick <= bodyp
    shooting_star = prior_uptrend and small_body and upper_wick >= 2 * bodyp and lower_wick <= bodyp

    if bullish_engulf:
        return ("Bullish Engulfing", "BUY", lp, "Strong bullish real-body engulfing after a decline")
    if bearish_engulf:
        return ("Bearish Engulfing", "SELL", hp, "Strong bearish real-body engulfing after a rise")
    if morning_star:
        return ("Morning Star", "BUY", min(l2, l1, lp), "Morning Star with long first candle and decisive confirmation")
    if evening_star:
        return ("Evening Star", "SELL", max(h2, h1, hp), "Evening Star with long first candle and decisive confirmation")
    if hammer:
        return ("Hammer", "BUY", lp, "Hammer after a decline")
    if shooting_star:
        return ("Shooting Star", "SELL", hp, "Shooting Star after a rise")
    return None


def detect_mcx_reversal_setup(p3, p2, p1, pattern_bar):
    """Detect six reversal patterns, prioritizing the reversal candle over a multi-bar prior trend."""
    def values(row):
        result = tuple(float(row[key]) for key in ("Open", "High", "Low", "Close"))
        if not all(math.isfinite(value) and value > 0 for value in result):
            raise ValueError("Non-finite or non-positive OHLC value")
        o, h, l, close = result
        if h < max(o, close) or l > min(o, close) or h < l:
            raise ValueError("Invalid OHLC candle")
        return result

    _, _, _, c3 = values(p3)
    o2, h2, l2, c2 = values(p2)
    o1, h1, l1, c1 = values(p1)
    op, hp, lp, cp = values(pattern_bar)
    body1, body2, bodyp = abs(c1-o1), abs(c2-o2), abs(cp-op)
    range1, range2, rangep = h1-l1, h2-l2, hp-lp
    if min(range1, range2, rangep) <= 0:
        return None

    bullish_previous, bearish_previous = c1 > o1, c1 < o1
    bullish, bearish = cp > op, cp < op

    # Engulfing needs only the immediately preceding opposite-colour candle.
    # Do not require a separately established three-candle trend or oversized body.
    bullish_engulf = bullish_previous is False and bullish and body1 > 0 and op <= c1 and cp >= o1
    bearish_engulf = bullish_previous and bearish and body1 > 0 and op >= c1 and cp <= o1

    # Star patterns retain their natural three-candle structure, but no longer
    # require a separately measured trend before the first candle.
    morning_star = (
        c2 < o2 and body2 >= 0.40 * range2 and body1 <= 0.60 * body2
        and bullish and cp > (o2+c2)/2
    )
    evening_star = (
        c2 > o2 and body2 >= 0.40 * range2 and body1 <= 0.60 * body2
        and bearish and cp < (o2+c2)/2
    )

    upper_wick, lower_wick = hp - max(op, cp), min(op, cp) - lp
    small_body = bodyp > 0 and bodyp <= rangep / 3
    hammer = small_body and lower_wick >= 1.5 * bodyp and upper_wick <= 1.5 * bodyp
    shooting_star = small_body and upper_wick >= 1.5 * bodyp and lower_wick <= 1.5 * bodyp

    if bullish_engulf:
        return ("Bullish Engulfing", "BUY", lp, "Bullish real-body engulfing of the immediately preceding candle")
    if bearish_engulf:
        return ("Bearish Engulfing", "SELL", hp, "Bearish real-body engulfing of the immediately preceding candle")
    if morning_star:
        return ("Morning Star", "BUY", min(l2, l1, lp), "Three-candle Morning Star reversal")
    if evening_star:
        return ("Evening Star", "SELL", max(h2, h1, hp), "Three-candle Evening Star reversal")
    if hammer:
        return ("Hammer", "BUY", lp, "Hammer-shaped reversal candle")
    if shooting_star:
        return ("Shooting Star", "SELL", hp, "Shooting-star-shaped reversal candle")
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


def select_next_mcx_option_expiry(expiries, today, min_days=7):
    """Return the nearest listed expiry at least min_days after today."""
    try:
        min_days = int(min_days)
    except (TypeError, ValueError):
        return None
    if min_days < 0:
        return None
    eligible = []
    for expiry_value in expiries or []:
        expiry_date = pd.to_datetime(expiry_value, errors="coerce")
        if pd.notna(expiry_date) and (expiry_date.date() - today).days >= min_days and expiry_date.date() > today:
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
    """Parse NSE Indices CSV while rejecting malformed or partial rows."""
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("NSE constituent response is empty")
    text = csv_text.lstrip("\ufeff").strip()
    if text.startswith("<") or "<html" in text[:500].lower() or "<!doctype" in text[:500].lower():
        raise ValueError("NSE constituent endpoint returned HTML instead of CSV")

    sample = "\n".join(line for line in text.splitlines() if line.strip())[:4096]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    try:
        reader = csv.reader(StringIO(text, newline=""), delimiter=delimiter, strict=True)
        rows = [row for row in reader if row and any(cell.strip() for cell in row)]
    except csv.Error as exc:
        raise ValueError(f"Malformed NSE constituent CSV: {exc}") from exc
    if not rows:
        raise ValueError("NSE constituent CSV contains no rows")

    headers = [str(value).strip().lstrip("\ufeff").lower() for value in rows[0]]
    try:
        symbol_col = headers.index("symbol")
    except ValueError as exc:
        raise ValueError("CSV must contain a Symbol column") from exc
    name_col = next((headers.index(label) for label in ("company name", "company") if label in headers), None)
    if name_col is None:
        raise ValueError("CSV must contain a Company Name column")

    pairs, seen = [], set()
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(headers):
            raise ValueError(
                f"Malformed NSE constituent CSV row {line_number}: "
                f"expected {len(headers)} columns, received {len(row)}"
            )
        name, symbol = str(row[name_col]).strip(), str(row[symbol_col]).strip().upper()
        if not name or not symbol:
            raise ValueError(f"Blank company name or symbol in NSE constituent CSV row {line_number}")
        if symbol not in seen:
            pairs.append((name, symbol))
            seen.add(symbol)
    return pairs


def validate_ohlcv(frame):
    """Reject malformed OHLCV bars before signal detection."""
    required = ("Open", "High", "Low", "Close", "Volume")
    if frame is None or frame.empty or any(c not in frame.columns for c in required):
        return False
    data = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
    if (data.isna().any().any() or not data.index.is_unique
            or not isinstance(data.index, pd.DatetimeIndex)
            or data.index.hasnans or not data.index.is_monotonic_increasing):
        return False
    if not all(math.isfinite(float(value)) for value in data.to_numpy().ravel()):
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
    if (index is None or len(index) < 2 or not index.is_unique
            or not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.is_monotonic_increasing):
        return False
    ordered = pd.DatetimeIndex(index)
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
    if (values.isna().any().any() or not values.index.is_unique
            or not isinstance(values.index, pd.DatetimeIndex)
            or values.index.hasnans or not values.index.is_monotonic_increasing):
        return False
    if not all(math.isfinite(float(value)) for value in values.to_numpy().ravel()):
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




def classify_trade_status(direction, ltp, entry, stop_loss, target):
    """Classify a retained signal against a current quote without changing its setup."""
    try:
        ltp, entry, stop_loss, target = map(float, (ltp, entry, stop_loss, target))
    except (TypeError, ValueError):
        return "QUOTE UNAVAILABLE"
    if direction not in ("BUY", "SELL") or not all(
        math.isfinite(value) and value > 0 for value in (ltp, entry, stop_loss, target)
    ):
        return "QUOTE UNAVAILABLE"
    if direction == "BUY":
        if ltp <= stop_loss:
            return "STOP-LOSS HIT"
        if ltp >= target:
            return "TARGET REACHED"
        if ltp < entry:
            return "ENTRY NOT REACHED"
        return "ENTRY ACTIVE"
    if ltp >= stop_loss:
        return "STOP-LOSS HIT"
    if ltp <= target:
        return "TARGET REACHED"
    if ltp > entry:
        return "ENTRY NOT REACHED"
    return "ENTRY ACTIVE"


