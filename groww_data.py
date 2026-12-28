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


@lru_cache(maxsize=1)
def _download_groww_instruments() -> pd.DataFrame:
    """Download Groww's published instrument CSV directly into memory.

    Avoid Groww SDK get_all_instruments(), which may try to write instruments.csv
    inside the read-only site-packages directory on Streamlit Cloud.
    """
    url = "https://growwapi-assets.groww.in/instruments/instrument.csv"
    response = pd.read_csv(url, dtype=str)
    if response.empty:
        raise RuntimeError("Groww instrument master CSV is empty")
    return response


def _get_mcx_instruments_frame(groww) -> pd.DataFrame:
    """Load Groww's live instrument master and retain active MCX futures."""
    instruments = _download_groww_instruments()
    required = {"exchange", "segment", "trading_symbol", "expiry_date"}
    missing = required.difference(instruments.columns)
    if missing:
        raise RuntimeError("Groww instrument master is missing columns: " + ", ".join(sorted(missing)))
    frame = instruments.copy()
    frame["exchange"] = frame["exchange"].astype(str).str.upper()
    frame["segment"] = frame["segment"].astype(str).str.upper()
    frame["trading_symbol"] = frame["trading_symbol"].astype(str)
    frame["expiry_date"] = pd.to_datetime(frame["expiry_date"], errors="coerce").dt.date
    today = datetime.now(IST).date()
    frame = frame[
        (frame["exchange"] == "MCX")
        & (frame["segment"] == "FNO")
        & (frame["expiry_date"].notna())
        & (frame["expiry_date"] >= today)
        & (frame["trading_symbol"].str.upper().str.endswith("FUT"))
    ].copy()
    return frame


def get_mcx_front_contracts() -> pd.DataFrame:
    """Return nearest-expiry active contracts for requested MCX commodity variants."""
    groww = get_groww_client()
    frame = _get_mcx_instruments_frame(groww)
    if frame.empty:
        raise RuntimeError("Groww instrument master returned no active MCX FNO futures")
    text_columns = [c for c in ("name", "underlying_symbol", "trading_symbol", "groww_symbol") if c in frame]
    frame["_search"] = frame[text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.upper()
    definitions = [
        ("Crude Oil", ("CRUDEOIL", "CRUDE OIL"), False),
        ("Crude Oil Mini", ("CRUDEOIL", "CRUDE OIL"), True),
        ("Gold", ("GOLD",), False),
        ("Gold Mini", ("GOLD",), True),
        ("Silver", ("SILVER",), False),
        ("Silver Mini", ("SILVER",), True),
        ("Silver Micro", ("SILVER",), True),
        ("Natural Gas", ("NATURALGAS", "NATURAL GAS"), False),
        ("Natural Gas Mini", ("NATURALGAS", "NATURAL GAS"), True),
    ]
    chosen = []
    for label, roots, mini in definitions:
        candidates = frame[frame["_search"].apply(lambda value: any(root in value for root in roots))]
        candidates = candidates[candidates["_search"].str.contains(r"\\bFUT\\b|FUT$", regex=True)]
        mini_mask = candidates["_search"].str.contains("MINI|MICRO", regex=True)
        if label == "Silver Micro":
            candidates = candidates[mini_mask & candidates["_search"].str.contains("MICRO", regex=True)]
        elif mini:
            candidates = candidates[mini_mask & ~candidates["_search"].str.contains("MICRO", regex=True)]
        else:
            candidates = candidates[~mini_mask]
        if candidates.empty:
            continue
        candidates = candidates.sort_values("expiry_date")
        row = candidates.iloc[0].to_dict()
        row["display_name"] = label
        chosen.append(row)
    if not chosen:
        raise RuntimeError("No active MCX futures matched Crude Oil, Gold, Silver or Natural Gas in Groww's instrument master")
    return pd.DataFrame(chosen)


def get_mcx_live_quotes() -> tuple[pd.DataFrame, list[str]]:
    """Fetch current MCX futures quotes from Groww; never substitute synthetic prices."""
    groww = get_groww_client()
    contracts = get_mcx_front_contracts()
    rows, errors = [], []
    for _, contract in contracts.iterrows():
        symbol = str(contract["trading_symbol"])
        try:
            _throttle_groww_request()
            quote = groww.get_quote(
                exchange=getattr(groww, "EXCHANGE_MCX", "MCX"),
                segment=getattr(groww, "SEGMENT_FNO", "FNO"),
                trading_symbol=symbol,
            )
            if isinstance(quote, dict) and "payload" in quote:
                quote = quote["payload"]
            if not isinstance(quote, dict):
                raise RuntimeError("Unexpected quote response: " + type(quote).__name__)
            price = quote.get("last_price", quote.get("ltp"))
            if price is None or float(price) <= 0:
                raise RuntimeError("Groww returned no valid last traded price")
            rows.append({
                "Instrument": contract["display_name"],
                "Contract": symbol,
                "Expiry": contract["expiry_date"],
                "LTP": float(price),
                "Change": quote.get("day_change"),
                "Change %": quote.get("day_change_perc"),
                "Volume": quote.get("volume"),
                "Last Trade": quote.get("last_trade_time"),
            })
        except Exception as exc:
            errors.append(f"{contract['display_name']} ({symbol}): {type(exc).__name__}: {str(exc)[:160]}")
    return pd.DataFrame(rows), errors
