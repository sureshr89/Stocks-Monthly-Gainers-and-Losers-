from __future__ import annotations

import os
import time
import threading
from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd


IST = ZoneInfo("Asia/Kolkata")

# Groww historical-data throttling: serialize requests and avoid burst traffic.
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0
_MIN_REQUEST_INTERVAL_SECONDS = 0.30
_MAX_RATE_LIMIT_RETRIES = 4


def _throttle_groww_request() -> None:
    global _LAST_REQUEST_AT
    with _REQUEST_LOCK:
        wait_for = _MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _LAST_REQUEST_AT)
        if wait_for > 0:
            time.sleep(wait_for)
        _LAST_REQUEST_AT = time.monotonic()


def _is_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "rate limit" in message or "too many requests" in message or "429" in message


def _get_historical_candles_with_retry(groww, **kwargs):
    for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
        _throttle_groww_request()
        try:
            return groww.get_historical_candles(**kwargs)
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt >= _MAX_RATE_LIMIT_RETRIES:
                raise
            # Exponential backoff prevents a retry storm after provider throttling.
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("Groww historical candle request exhausted retries")


def _access_token() -> str | None:
    token = os.getenv("GROWW_ACCESS_TOKEN")
    if token:
        return token.strip()
    try:
        import streamlit as st
        return str(st.secrets.get("GROWW_ACCESS_TOKEN", "")).strip() or None
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_groww_client():
    token = _access_token()
    if not token:
        raise RuntimeError("Groww access token is not configured")
    try:
        from growwapi import GrowwAPI
    except ImportError as exc:
        raise RuntimeError("Groww SDK is not installed; add growwapi to requirements") from exc
    return GrowwAPI(token)


def get_groww_history(symbol: str, days: int = 5) -> pd.DataFrame:
    """Fetch NSE 5-minute candles from Groww and return validated-schema columns."""
    groww = get_groww_client()
    now = datetime.now(IST)
    start = now - timedelta(days=days)
    response = _get_historical_candles_with_retry(
        groww,
        exchange=groww.EXCHANGE_NSE,
        segment=groww.SEGMENT_CASH,
        groww_symbol=f"NSE-{symbol.upper()}",
        start_time=start.strftime("%Y-%m-%d %H:%M:%S"),
        end_time=now.strftime("%Y-%m-%d %H:%M:%S"),
        candle_interval=groww.CANDLE_INTERVAL_MIN_5,
    )
    if isinstance(response, dict):
        rows = response.get("candles", [])
    elif isinstance(response, (list, tuple)):
        rows = response
    else:
        raise RuntimeError(f"Unexpected Groww candle response type: {type(response).__name__}")
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    frame = pd.DataFrame(rows)
    if frame.shape[1] < 6:
        raise RuntimeError(f"Groww returned {frame.shape[1]} candle columns; expected 6")
    frame = frame.iloc[:, :6]
    frame.columns = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
    # Groww historical candles return Unix epoch seconds. Also accept ISO strings
    # defensively in case the SDK changes its response representation.
    raw_timestamps = frame["Timestamp"]
    numeric_timestamps = pd.to_numeric(raw_timestamps, errors="coerce")
    if numeric_timestamps.notna().all():
        timestamps = pd.to_datetime(numeric_timestamps, unit="s", utc=True).dt.tz_convert(IST)
    else:
        timestamps = pd.to_datetime(raw_timestamps, errors="coerce")
        if timestamps.dt.tz is None:
            timestamps = timestamps.dt.tz_localize(IST)
        else:
            timestamps = timestamps.dt.tz_convert(IST)
    frame["Timestamp"] = timestamps
    frame = frame.dropna(subset=["Timestamp"]).set_index("Timestamp")
    if frame.empty:
        raise RuntimeError("Groww returned no parseable candle timestamps")
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame[["Open", "High", "Low", "Close", "Volume"]].sort_index()
