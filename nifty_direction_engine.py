"""Multi-factor NIFTY 50 directional signal engine.

The spot index is used for price structure only (no spot volume/OI).
Participation comes from NIFTY futures; options positioning comes from
successive timestamped Dhan option-chain snapshots.
"""
from __future__ import annotations

from datetime import datetime
import math
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
SIGNAL_THRESHOLD = 70
MIN_SCORE_GAP = 15


def _finite(value):
    try:
        number = float(value)
        return math.isfinite(number)
    except (TypeError, ValueError):
        return False


def _ema(series: pd.Series, span: int):
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _session_rows(frame: pd.DataFrame, now=None):
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    data = frame.copy().sort_index()
    if data.index.tz is None:
        data.index = data.index.tz_localize(IST)
    else:
        data.index = data.index.tz_convert(IST)
    today = (now or datetime.now(IST)).date()
    return data.loc[[stamp.date() == today for stamp in data.index]]


def make_option_chain_snapshot(chain: dict) -> dict:
    """Flatten one Dhan option-chain response for later OI/volume comparison."""
    if not isinstance(chain, dict) or not isinstance(chain.get("oc"), dict):
        return {"captured_at": datetime.now(IST).isoformat(), "strikes": {}}
    strikes = {}
    for strike_text, sides in chain["oc"].items():
        if not isinstance(sides, dict):
            continue
        try:
            strike = float(strike_text)
        except (TypeError, ValueError):
            continue
        row = {}
        for side in ("ce", "pe"):
            option = sides.get(side) or {}
            if not isinstance(option, dict):
                continue
            values = {}
            for key in ("oi", "volume", "last_price"):
                value = option.get(key)
                values[key] = float(value) if _finite(value) else None
            row[side] = values
        strikes[str(strike)] = row
    return {
        "captured_at": datetime.now(IST).isoformat(),
        "underlying": float(chain.get("last_price")) if _finite(chain.get("last_price")) else None,
        "strikes": strikes,
    }


def _option_flow(current: dict, previous: dict | None):
    if not previous or not isinstance(previous.get("strikes"), dict):
        return None
    prev = previous["strikes"]
    curr = current.get("strikes", {})
    if not curr or not prev:
        return None
    underlying = current.get("underlying")
    if not _finite(underlying):
        return None
    # Restrict the flow calculation to the ATM neighbourhood to avoid distant
    # strikes dominating the signal simply because their OI is large.
    common = []
    for key, sides in curr.items():
        try:
            strike = float(key)
        except (TypeError, ValueError):
            continue
        if abs(strike - float(underlying)) / float(underlying) <= 0.012:
            common.append((strike, sides, prev.get(key, {})))
    if len(common) < 3:
        return None

    totals = {
        "call_write": 0.0, "call_unwind": 0.0,
        "put_write": 0.0, "put_unwind": 0.0,
        "call_volume": 0.0, "put_volume": 0.0,
        "call_premium_up": 0.0, "put_premium_up": 0.0,
        "matched_oi": 0.0,
    }
    for _, sides, old_sides in common:
        for side, write_key, unwind_key, volume_key, premium_key in (
            ("ce", "call_write", "call_unwind", "call_volume", "call_premium_up"),
            ("pe", "put_write", "put_unwind", "put_volume", "put_premium_up"),
        ):
            new = sides.get(side) or {}
            old = old_sides.get(side) or {}
            if not all(_finite(new.get(k)) and _finite(old.get(k)) for k in ("oi", "volume", "last_price")):
                continue
            doi = float(new["oi"]) - float(old["oi"])
            dvol = max(0.0, float(new["volume"]) - float(old["volume"]))
            dpremium = float(new["last_price"]) - float(old["last_price"])
            totals["matched_oi"] += abs(float(old["oi"]))
            totals[volume_key] += dvol
            if dpremium > 0:
                totals[premium_key] += dvol
            if doi > 0 and dpremium < 0:
                totals[write_key] += doi
            elif doi < 0 and dpremium > 0:
                totals[unwind_key] += -doi
    if totals["matched_oi"] <= 0:
        return None
    return totals


def evaluate_nifty_direction(
    spot_candles: pd.DataFrame,
    futures_candles: pd.DataFrame,
    option_chain: dict,
    previous_chain_snapshot: dict | None,
    previous_close: float,
    now=None,
) -> dict:
    """Return BUY/SELL/NO TRADE plus explainable directional scores."""
    now = now or datetime.now(IST)
    empty = {
        "Index": "NIFTY 50", "Signal": "NO TRADE", "Pattern": "Multi-factor OI + volume",
        "Bullish Score": 0, "Bearish Score": 0, "Confidence": 0,
        "Entry": None, "Stop Loss": None, "Target 1": None, "Target 2": None,
        "Target 3": None, "Latest Completed Candle (IST)": None,
        "Signal Age (min)": None, "Reason": "Waiting for complete live inputs",
        "Components": {}, "Option Flow": "Warming up: need two option-chain snapshots",
    }
    spot = _session_rows(spot_candles, now)
    fut = _session_rows(futures_candles, now)
    if len(spot) < 2 or len(fut) < 3:
        empty["Reason"] = "Need at least two completed NIFTY spot candles and three completed NIFTY futures candles."
        return empty

    spot = spot.apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"])
    fut = fut.apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(spot) < 2 or len(fut) < 3:
        empty["Reason"] = "Live candle data is incomplete."
        return empty
    spot_end = spot.index[-1] + pd.Timedelta(minutes=1)
    futures_end = fut.index[-1] + pd.Timedelta(minutes=1)
    spot_age = (pd.Timestamp(now) - spot_end).total_seconds()
    sync_gap = abs((spot_end - futures_end).total_seconds())
    if spot_age > 150 or sync_gap > 120:
        empty["Reason"] = "NO TRADE: NIFTY spot/futures candles are stale or not time-aligned."
        return empty
    last_spot = spot.iloc[-1]
    last_fut = fut.iloc[-1]
    spot_close = float(last_spot["Close"])
    fut_close = float(last_fut["Close"])
    if not all(_finite(v) and float(v) > 0 for v in (spot_close, fut_close, previous_close)):
        empty["Reason"] = "Invalid NIFTY spot/futures/previous-close values."
        return empty

    bull = 0.0
    bear = 0.0
    components = {}
    today_open = float(spot["Open"].iloc[0])
    if spot_close > today_open and spot_close > float(previous_close):
        bull += 7
        components["spot_structure"] = "Above today's open and previous close"
    elif spot_close < today_open and spot_close < float(previous_close):
        bear += 7
        components["spot_structure"] = "Below today's open and previous close"
    else:
        components["spot_structure"] = "Mixed versus open/previous close"

    # Trend context uses the available multi-session history, while today's
    # decision is based only on the latest completed session candle.
    spot_all = spot_candles.copy().sort_index()
    spot_all = spot_all.apply(pd.to_numeric, errors="coerce").dropna(subset=["Close"])
    ema9 = _ema(spot_all["Close"], 9).iloc[-1] if len(spot_all) >= 9 else None
    ema21 = _ema(spot_all["Close"], 21).iloc[-1] if len(spot_all) >= 21 else None
    if _finite(ema9) and _finite(ema21):
        if spot_close > float(ema9) > float(ema21):
            bull += 8
            components["spot_ema"] = "Bullish EMA 9/21 alignment"
        elif spot_close < float(ema9) < float(ema21):
            bear += 8
            components["spot_ema"] = "Bearish EMA 9/21 alignment"
        else:
            components["spot_ema"] = "EMA alignment mixed"
    else:
        components["spot_ema"] = "Insufficient EMA history"

    # NIFTY futures OI is the primary participation signal.
    oi_col = next((c for c in ("OI", "oi", "Open Interest", "open_interest") if c in fut.columns), None)
    oi_state = "Unavailable"
    futures_oi_valid = False
    if oi_col and len(fut) >= 3 and _finite(fut[oi_col].iloc[-1]) and _finite(fut[oi_col].iloc[-3]):
        oi_change = float(fut[oi_col].iloc[-1]) - float(fut[oi_col].iloc[-3])
        price_change = fut_close - float(fut["Close"].iloc[-3])
        base_oi = abs(float(fut[oi_col].iloc[-3]))
        pct_oi = (oi_change / base_oi * 100) if base_oi else 0.0
        futures_oi_valid = base_oi > 0
        if price_change > 0 and oi_change > 0:
            bull += 25
            oi_state = f"Long buildup · OI {pct_oi:+.2f}%"
        elif price_change < 0 and oi_change > 0:
            bear += 25
            oi_state = f"Short buildup · OI {pct_oi:+.2f}%"
        elif price_change > 0 and oi_change < 0:
            bull += 15
            oi_state = f"Short covering · OI {pct_oi:+.2f}%"
        elif price_change < 0 and oi_change < 0:
            bear += 15
            oi_state = f"Long unwinding · OI {pct_oi:+.2f}%"
        else:
            oi_state = "No material price/OI alignment"
    components["futures_positioning"] = oi_state

    # Volume burst relative to the five immediately preceding completed bars.
    volume_state = "Unavailable"
    if len(fut) >= 6:
        baseline = pd.to_numeric(fut["Volume"].iloc[-6:-1], errors="coerce")
        current_volume = float(last_fut["Volume"])
        if baseline.notna().all() and float(baseline.mean()) > 0:
            volume_ratio = current_volume / float(baseline.mean())
            fut_change = fut_close - float(fut["Close"].iloc[-2])
            if volume_ratio >= 1.5:
                if fut_change > 0:
                    bull += 15
                    volume_state = f"Strong futures volume · {volume_ratio:.2f}x baseline"
                elif fut_change < 0:
                    bear += 15
                    volume_state = f"Strong futures volume · {volume_ratio:.2f}x baseline"
            elif volume_ratio >= 1.15:
                if fut_change > 0:
                    bull += 7
                elif fut_change < 0:
                    bear += 7
                volume_state = f"Above-normal futures volume · {volume_ratio:.2f}x baseline"
            else:
                volume_state = f"Normal/low futures volume · {volume_ratio:.2f}x baseline"
    components["futures_volume"] = volume_state

    # Futures VWAP uses futures traded volume, never NIFTY spot volume.
    if "Volume" in fut.columns and float(pd.to_numeric(fut["Volume"], errors="coerce").fillna(0).sum()) > 0:
        typical = (fut["High"] + fut["Low"] + fut["Close"]) / 3
        weights = pd.to_numeric(fut["Volume"], errors="coerce").fillna(0)
        vwap = float((typical * weights).sum() / weights.sum())
        if fut_close > vwap:
            bull += 5
            vwap_state = f"Futures above session VWAP ({vwap:.2f})"
        elif fut_close < vwap:
            bear += 5
            vwap_state = f"Futures below session VWAP ({vwap:.2f})"
        else:
            vwap_state = "Futures at session VWAP"
    else:
        vwap_state = "Futures VWAP unavailable"
    components["futures_vwap"] = vwap_state

    current_snapshot = make_option_chain_snapshot(option_chain)
    flow = _option_flow(current_snapshot, previous_chain_snapshot)
    if flow:
        denominator = max(flow["matched_oi"], 1.0)
        call_write_pct = flow["call_write"] / denominator * 100
        call_unwind_pct = flow["call_unwind"] / denominator * 100
        put_write_pct = flow["put_write"] / denominator * 100
        put_unwind_pct = flow["put_unwind"] / denominator * 100
        # Each options sub-signal is capped; a single strike cannot dominate.
        if call_unwind_pct >= 0.03:
            bull += min(10, 5 + call_unwind_pct * 30)
        if put_write_pct >= 0.03:
            bull += min(10, 5 + put_write_pct * 30)
        if call_write_pct >= 0.03:
            bear += min(10, 5 + call_write_pct * 30)
        if put_unwind_pct >= 0.03:
            bear += min(10, 5 + put_unwind_pct * 30)
        if flow["call_volume"] > 0 and flow["call_premium_up"] > 0:
            bull += 2
        if flow["put_volume"] > 0 and flow["put_premium_up"] > 0:
            bear += 2
        components["options_oi_flow"] = (
            f"CE writing {call_write_pct:.3f}% · CE unwinding {call_unwind_pct:.3f}% · "
            f"PE writing {put_write_pct:.3f}% · PE unwinding {put_unwind_pct:.3f}%"
        )
        components["options_volume"] = (
            f"CE volume Δ {flow['call_volume']:.0f} · PE volume Δ {flow['put_volume']:.0f}"
        )
        option_flow_state = "Two-snapshot option-chain flow available"
    else:
        option_flow_state = "Warming up: need two comparable option-chain snapshots"
        components["options_oi_flow"] = option_flow_state
        components["options_volume"] = "No comparable volume delta yet"
    components["option_flow_state"] = option_flow_state

    bull = min(100.0, bull)
    bear = min(100.0, bear)
    signal = "NO TRADE"
    if futures_oi_valid and flow and bull >= SIGNAL_THRESHOLD and bull - bear >= MIN_SCORE_GAP:
        signal = "BUY"
    elif futures_oi_valid and flow and bear >= SIGNAL_THRESHOLD and bear - bull >= MIN_SCORE_GAP:
        signal = "SELL"

    # Underlying spot risk levels are reference levels only. Actual CE/PE
    # premium entry, stop and targets are calculated separately from option data.
    spot_range = spot.tail(5)
    tr = pd.concat([
        spot["High"] - spot["Low"],
        (spot["High"] - spot["Close"].shift()).abs(),
        (spot["Low"] - spot["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    atr = float(tr.tail(14).mean()) if len(tr.dropna()) else spot_close * 0.002
    atr = atr if _finite(atr) and atr > 0 else spot_close * 0.002
    if signal == "BUY":
        stop = min(float(spot_range["Low"].min()), spot_close - 0.8 * atr)
        if stop >= spot_close:
            stop = spot_close - 1.0 * atr
    elif signal == "SELL":
        stop = max(float(spot_range["High"].max()), spot_close + 0.8 * atr)
        if stop <= spot_close:
            stop = spot_close + 1.0 * atr
    else:
        stop = None
    risk = abs(spot_close - stop) if stop is not None else None
    end_time = spot.index[-1] + pd.Timedelta(minutes=1)
    age = max(0.0, (pd.Timestamp.now(tz=IST) - (end_time if end_time.tzinfo else end_time.tz_localize(IST))).total_seconds() / 60)
    if not futures_oi_valid:
        reasons_note = "NO TRADE gate: NIFTY futures OI data is unavailable or invalid"
    elif not flow:
        reasons_note = "NO TRADE gate: waiting for a second comparable option-chain snapshot"
    else:
        reasons_note = "OI and option-chain snapshot gates passed"
    reasons = [f"Bullish {bull:.0f}/100", f"Bearish {bear:.0f}/100", oi_state, volume_state, option_flow_state, reasons_note]
    result = {
        **empty,
        "Signal": signal,
        "Bullish Score": round(bull),
        "Bearish Score": round(bear),
        "Confidence": round(max(bull, bear)),
        "Entry": round(spot_close, 2) if signal in ("BUY", "SELL") else None,
        "Stop Loss": round(float(stop), 2) if stop is not None else None,
        "Target 1": round(spot_close + (1 if signal == "BUY" else -1) * risk, 2) if risk and signal in ("BUY", "SELL") else None,
        "Target 2": round(spot_close + (1 if signal == "BUY" else -1) * 1.5 * risk, 2) if risk and signal in ("BUY", "SELL") else None,
        "Target 3": round(spot_close + (1 if signal == "BUY" else -1) * 2 * risk, 2) if risk and signal in ("BUY", "SELL") else None,
        "Latest Completed Candle (IST)": end_time.strftime("%d %b %Y %H:%M"),
        "Signal Age (min)": round(age, 1),
        "Reason": " · ".join(reasons),
        "Components": components,
        "Option Flow": option_flow_state,
        "Current Chain Snapshot": current_snapshot,
    }
    return result
