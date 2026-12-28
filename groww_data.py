from __future__ import annotations

import os
from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd


IST = ZoneInfo("Asia/Kolkata")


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
    response = groww.get_historical_candles(
        exchange=groww.EXCHANGE_NSE,
        segment=groww.SEGMENT_CASH,
        groww_symbol=f"NSE-{symbol.upper()}",
        start_time=start.strftime("%Y-%m-%d %H:%M:%S"),
        end_time=now.strftime("%Y-%m-%d %H:%M:%S"),
        candle_interval=groww.CANDLE_INTERVAL_MIN_5,
    )
    rows = response.get("candles", []) if isinstance(response, dict) else []
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    frame = pd.DataFrame(rows)
    if frame.shape[1] < 6:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    frame = frame.iloc[:, :6]
    frame.columns = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
    # Groww timestamps are exchange-local wall-clock timestamps (no UTC offset).
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    frame = frame.dropna(subset=["Timestamp"]).set_index("Timestamp")
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame[["Open", "High", "Low", "Close", "Volume"]].sort_index()
