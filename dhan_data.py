from __future__ import annotations
import os
import threading
import time
from datetime import datetime, timedelta
from functools import lru_cache
from io import BytesIO
from zoneinfo import ZoneInfo
import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
BASE_URL = "https://api.dhan.co/v2"
INSTRUMENT_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"

_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0
_MIN_REQUEST_INTERVAL_SECONDS = 0.40
_MAX_RETRIES = 5

def _secret(name):
    value = os.getenv(name, "")
    if value:
        return value.strip()
    try:
        import streamlit as st
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""

def get_dhan_client():
    client_id, token = _secret("DHAN_CLIENT_ID"), _secret("DHAN_ACCESS_TOKEN")
    if not client_id or not token:
        raise RuntimeError("Configure DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Streamlit Secrets")
    return client_id, token

def _headers():
    client_id, token = get_dhan_client()
    return {"access-token": token, "client-id": client_id, "Content-Type": "application/json", "Accept": "application/json"}

def _post(path, payload):
    global _LAST_REQUEST_AT
    last_error = None
    for attempt in range(_MAX_RETRIES):
        with _REQUEST_LOCK:
            wait_for = _MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _LAST_REQUEST_AT)
            if wait_for > 0:
                time.sleep(wait_for)
            try:
                response = requests.post(
                    BASE_URL + path, headers=_headers(), json=payload, timeout=25
                )
            finally:
                _LAST_REQUEST_AT = time.monotonic()

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else min(2 ** attempt, 16)
            except (TypeError, ValueError):
                delay = min(2 ** attempt, 16)
            last_error = RuntimeError(
                f"Dhan API rate limit (HTTP 429): {response.text[:180]}"
            )
            if attempt < _MAX_RETRIES - 1:
                time.sleep(max(delay, 1.0))
                continue
            raise last_error

        if response.status_code >= 400:
            raise RuntimeError(
                f"Dhan API HTTP {response.status_code}: {response.text[:220]}"
            )
        data = response.json()
        if isinstance(data, dict) and str(data.get("status", "")).lower() == "failure":
            raise RuntimeError(
                str(data.get("remarks") or data.get("message") or data)[:220]
            )
        return data

    raise last_error or RuntimeError("Dhan API request failed after retries")

@lru_cache(maxsize=1)
def _instrument_master():
    response = requests.get(INSTRUMENT_URL, timeout=30)
    response.raise_for_status()
    frame = pd.read_csv(BytesIO(response.content), dtype=str, low_memory=False)
    required = {"SEM_SMST_SECURITY_ID", "SEM_EXM_EXCH_ID", "SEM_INSTRUMENT_NAME", "SEM_TRADING_SYMBOL"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("Dhan instrument master is empty or has an unexpected schema")
    return frame

def _nse_security_id(symbol):
    frame = _instrument_master()
    matches = frame[
        (frame["SEM_EXM_EXCH_ID"].str.upper() == "NSE")
        & (frame["SEM_INSTRUMENT_NAME"].str.upper() == "EQUITY")
        & (frame["SEM_TRADING_SYMBOL"].str.upper() == symbol.upper())
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one Dhan NSE equity match for {symbol}; found {len(matches)}")
    return str(matches.iloc[0]["SEM_SMST_SECURITY_ID"])

def get_dhan_history(symbol, days=5):
    security_id = _nse_security_id(symbol)
    now = datetime.now(IST)
    start = now - timedelta(days=max(2, min(int(days), 30)))
    payload = {
        "securityId": security_id, "exchangeSegment": "NSE_EQ", "instrument": "EQUITY",
        "interval": "5", "oi": False,
        "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
        "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
    }
    response = _post("/charts/intraday", payload)
    data = response.get("data", response)
    if not isinstance(data, dict) or not data.get("timestamp"):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    keys = ("open", "high", "low", "close", "volume", "timestamp")
    if any(key not in data for key in keys):
        raise RuntimeError("Dhan intraday response is missing OHLCV fields")
    frame = pd.DataFrame({
        "Open": data["open"], "High": data["high"], "Low": data["low"],
        "Close": data["close"], "Volume": data["volume"],
    })
    ts = pd.to_datetime(pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True)
    frame.index = ts.tz_convert(IST)
    frame.index.name = "Timestamp"
    return frame.sort_index()

def get_mcx_front_contracts():
    frame = _instrument_master().copy()
    frame["exchange"] = frame["SEM_EXM_EXCH_ID"].str.upper()
    frame["instrument"] = frame["SEM_INSTRUMENT_NAME"].str.upper()
    frame["symbol"] = frame["SEM_TRADING_SYMBOL"].str.upper()
    custom = "SEM_CUSTOM_SYMBOL" if "SEM_CUSTOM_SYMBOL" in frame.columns else "SEM_TRADING_SYMBOL"
    frame["display"] = frame[custom].fillna(frame["SEM_TRADING_SYMBOL"]).str.upper()
    if "SEM_EXPIRY_DATE" not in frame.columns:
        raise RuntimeError("Dhan instrument master has no expiry-date column")
    frame["expiry"] = pd.to_datetime(frame["SEM_EXPIRY_DATE"], errors="coerce").dt.date
    today = datetime.now(IST).date()
    frame = frame[
        (frame["exchange"] == "MCX") & (frame["instrument"] == "FUTCOM")
        & frame["expiry"].notna() & (frame["expiry"] >= today)
    ].copy()
    definitions = [
        ("Crude Oil", "CRUDEOIL", "standard"), ("Crude Oil Mini", "CRUDEOIL", "mini"),
        ("Gold", "GOLD", "standard"), ("Gold Mini", "GOLD", "mini"),
        ("Silver", "SILVER", "standard"), ("Silver Mini", "SILVER", "mini"),
        ("Silver Micro", "SILVER", "micro"), ("Natural Gas", "NATURALGAS", "standard"),
        ("Natural Gas Mini", "NATURALGAS", "mini"),
    ]
    chosen = []
    for label, root, variant in definitions:
        candidates = frame[(frame["symbol"] + " " + frame["display"]).str.contains(root, regex=False)].copy()
        mini = (
            candidates["symbol"].str.contains("MINI", na=False)
            | candidates["display"].str.contains("MINI", na=False)
            | candidates["symbol"].str.contains(r"^(?:CRUDEOIL|GOLD|SILVER|NATURALGAS)M(?:$|[-_0-9])", regex=True, na=False)
        )
        micro = (
            candidates["symbol"].str.contains("MICRO", na=False)
            | candidates["display"].str.contains("MICRO", na=False)
            | candidates["symbol"].str.contains(r"^SILVERMIC(?:$|[-_0-9])", regex=True, na=False)
        )
        if variant == "standard":
            candidates = candidates[~mini & ~micro]
        elif variant == "mini":
            candidates = candidates[mini & ~micro]
        else:
            candidates = candidates[micro]
        if not candidates.empty:
            row = candidates.sort_values("expiry").iloc[0]
            chosen.append({
                "Instrument": label, "Contract": row["SEM_TRADING_SYMBOL"],
                "Security ID": str(row["SEM_SMST_SECURITY_ID"]), "Expiry": row["expiry"],
            })
    if not chosen:
        raise RuntimeError("No requested active MCX FUTCOM contracts found in Dhan instrument master")
    return pd.DataFrame(chosen)

def get_mcx_history(security_id, interval="5", days=5):
    """Fetch 5-minute OHLCV for one resolved MCX FUTCOM contract."""
    if str(interval) not in {"5"}:
        raise ValueError("MCX scanner supports completed 5-minute candles only")
    now = datetime.now(IST)
    start = now - timedelta(days=max(2, min(int(days), 30)))
    payload = {
        "securityId": str(security_id), "exchangeSegment": "MCX_COMM",
        "instrument": "FUTCOM", "interval": str(interval), "oi": False,
        "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
        "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
    }
    response = _post("/charts/intraday", payload)
    data = response.get("data", response)
    if not isinstance(data, dict) or not data.get("timestamp"):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    keys = ("open", "high", "low", "close", "volume", "timestamp")
    if any(key not in data for key in keys):
        raise RuntimeError("Dhan MCX intraday response is missing OHLCV fields")
    frame = pd.DataFrame({
        "Open": data["open"], "High": data["high"], "Low": data["low"],
        "Close": data["close"], "Volume": data["volume"],
    })
    ts = pd.to_datetime(pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True)
    frame.index = ts.tz_convert(IST)
    frame.index.name = "Timestamp"
    return frame.sort_index()

def get_mcx_live_quotes():
    contracts = get_mcx_front_contracts()
    ids = [int(value) for value in contracts["Security ID"]]
    response = _post("/marketfeed/quote", {"MCX_COMM": ids})
    data = response.get("data", response)
    segment = data.get("MCX_COMM", {}) if isinstance(data, dict) else {}
    rows, errors = [], []
    for _, contract in contracts.iterrows():
        sid = str(contract["Security ID"])
        quote = segment.get(sid, segment.get(int(sid), {})) if isinstance(segment, dict) else {}
        if not isinstance(quote, dict) or not quote:
            errors.append(f'{contract["Instrument"]} ({contract["Contract"]}): no quote returned')
            continue
        try:
            ltp = float(quote.get("last_price", quote.get("ltp")))
            if ltp <= 0:
                raise ValueError("invalid LTP")
            ohlc = quote.get("ohlc") or {}
            prev_close = float(ohlc["close"]) if ohlc.get("close") else None
            change = ltp - prev_close if prev_close else None
            pct = change / prev_close * 100 if prev_close else None
            rows.append({
                "Instrument": contract["Instrument"], "Contract": contract["Contract"],
                "Expiry": contract["Expiry"], "LTP": ltp, "Change": change,
                "Change %": pct, "Volume": quote.get("volume"),
            })
        except (TypeError, ValueError) as exc:
            errors.append(f'{contract["Instrument"]} ({contract["Contract"]}): {exc}')
    return pd.DataFrame(rows), errors

def get_nifty_index_quote():
    """Fetch the Nifty 50 index snapshot from Dhan's index market-feed segment."""
    frame = _instrument_master().copy()
    frame["exchange"] = frame["SEM_EXM_EXCH_ID"].astype(str).str.upper().str.strip()
    frame["instrument"] = frame["SEM_INSTRUMENT_NAME"].astype(str).str.upper().str.strip()
    frame["symbol"] = frame["SEM_TRADING_SYMBOL"].astype(str).str.upper().str.strip()
    custom = "SEM_CUSTOM_SYMBOL" if "SEM_CUSTOM_SYMBOL" in frame.columns else "SEM_TRADING_SYMBOL"
    frame["display"] = frame[custom].fillna(frame["SEM_TRADING_SYMBOL"]).astype(str).str.upper().str.strip()
    matches = frame[
        (frame["exchange"] == "NSE")
        & (frame["instrument"] == "INDEX")
        & (
            frame["symbol"].isin(["NIFTY", "NIFTY 50"])
            | frame["display"].isin(["NIFTY", "NIFTY 50", "NIFTY 50 INDEX"])
        )
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one Nifty 50 index instrument in Dhan master; found {len(matches)}")
    security_id = int(matches.iloc[0]["SEM_SMST_SECURITY_ID"])
    response = _post("/marketfeed/quote", {"IDX_I": [security_id]})
    data = response.get("data", response)
    segment = data.get("IDX_I", {}) if isinstance(data, dict) else {}
    quote = segment.get(str(security_id), segment.get(security_id, {})) if isinstance(segment, dict) else {}
    if not isinstance(quote, dict) or not quote:
        raise RuntimeError("Dhan did not return a Nifty 50 index quote")
    ohlc = quote.get("ohlc") or {}
    ltp = float(quote.get("last_price", quote.get("ltp")))
    day_open = float(ohlc["open"])
    previous_close = float(ohlc["close"])
    if day_open <= 0 or previous_close <= 0 or ltp <= 0:
        raise RuntimeError("Dhan Nifty quote contains invalid LTP/open/previous-close values")
    return {
        "ltp": ltp,
        "open": day_open,
        "previous_close": previous_close,
        "open_change_pct": (ltp - day_open) / day_open * 100,
        "previous_close_change_pct": (ltp - previous_close) / previous_close * 100,
    }


INDEX_SECURITY_IDS = {
    "NIFTY 50": "13",
    "BANK NIFTY": "25",
    "SENSEX": "51",
    "FINNIFTY": "27",
    "MIDCPNIFTY": "442",
}


def get_all_index_quotes():
    """Fetch LTP, session open and previous close for all five spot indices in one request."""
    response = _post(
        "/marketfeed/quote",
        {"IDX_I": [int(value) for value in INDEX_SECURITY_IDS.values()]},
    )
    data = response.get("data", response)
    segment = data.get("IDX_I", {}) if isinstance(data, dict) else {}
    if not isinstance(segment, dict):
        segment = {}
    quotes = {}
    for name, security_id in INDEX_SECURITY_IDS.items():
        quote = segment.get(str(security_id), segment.get(int(security_id), {}))
        if not isinstance(quote, dict) or not quote:
            quotes[name] = {"direction": "UNAVAILABLE", "reason": "Dhan quote missing"}
            continue
        try:
            ohlc = quote.get("ohlc") or {}
            ltp = float(quote.get("last_price", quote.get("ltp")))
            day_open = float(ohlc["open"])
            previous_close = float(ohlc["close"])
            if not all(value > 0 for value in (ltp, day_open, previous_close)):
                raise ValueError("non-positive LTP/open/previous close")
            if ltp > day_open and ltp > previous_close:
                direction = "BULLISH"
            elif ltp < day_open and ltp < previous_close:
                direction = "BEARISH"
            else:
                direction = "MIXED"
            quotes[name] = {
                "ltp": ltp,
                "open": day_open,
                "previous_close": previous_close,
                "open_change_pct": (ltp - day_open) / day_open * 100,
                "previous_close_change_pct": (ltp - previous_close) / previous_close * 100,
                "direction": direction,
                "reason": "LTP compared with today's open and previous close",
            }
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            quotes[name] = {"direction": "UNAVAILABLE", "reason": "Invalid LTP/open/previous-close values"}
    return quotes


def get_index_history(index_name: str):
    """Fetch current-session 5-minute OHLC candles for an index spot instrument.

    Index spot has no dependable traded-volume field, so this deliberately
    returns OHLC only and the index scanner never applies volume filters.
    """
    if index_name not in INDEX_SECURITY_IDS:
        raise ValueError(f"Unsupported index: {index_name}")
    now = datetime.now(IST)
    today = now.strftime("%Y-%m-%d")
    payload = {
        "securityId": INDEX_SECURITY_IDS[index_name],
        "exchangeSegment": "IDX_I",
        "instrument": "INDEX",
        "interval": "5",
        "oi": False,
        "fromDate": f"{today} 09:00:00",
        "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
    }
    response = _post("/charts/intraday", payload)
    data = response.get("data", response)
    if not isinstance(data, dict) or not data.get("timestamp"):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    keys = ("open", "high", "low", "close", "timestamp")
    if any(key not in data for key in keys):
        raise RuntimeError("Dhan index intraday response is missing OHLC fields")
    frame = pd.DataFrame({
        "Open": data["open"], "High": data["high"],
        "Low": data["low"], "Close": data["close"],
    })
    ts = pd.to_datetime(pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True)
    frame.index = ts.tz_convert(IST)
    frame.index.name = "Timestamp"
    return frame.sort_index()
