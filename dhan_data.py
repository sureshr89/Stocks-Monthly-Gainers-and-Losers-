from __future__ import annotations
import os
import re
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


def _classify_index_direction(ltp, day_open, previous_close):
    """Classify direction only when LTP clears both today's open and prior close."""
    try:
        ltp, day_open, previous_close = map(float, (ltp, day_open, previous_close))
    except (TypeError, ValueError):
        return "UNAVAILABLE"
    if not all(pd.notna(value) and value > 0 for value in (ltp, day_open, previous_close)):
        return "UNAVAILABLE"
    if ltp > day_open and ltp > previous_close:
        return "BULLISH"
    if ltp < day_open and ltp < previous_close:
        return "BEARISH"
    return "MIXED"

_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0
_MIN_REQUEST_INTERVAL_SECONDS = 0.21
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
    """POST to Dhan with bounded retries for rate limits and transient gateway failures."""
    global _LAST_REQUEST_AT
    last_error = None
    transient_statuses = {500, 502, 503, 504}
    max_attempts = max(_MAX_RETRIES, 3)

    for attempt in range(max_attempts):
        response = None
        try:
            # Reserve a globally paced request start, then release the lock
            # before network I/O so bounded worker pools can overlap latency.
            with _REQUEST_LOCK:
                wait_for = _MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _LAST_REQUEST_AT)
                if wait_for > 0:
                    time.sleep(wait_for)
                _LAST_REQUEST_AT = time.monotonic()
            response = requests.post(
                BASE_URL + path, headers=_headers(), json=payload, timeout=25
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = RuntimeError(
                f"Dhan API network error ({type(exc).__name__}) on {path}: {str(exc)[:140]}"
            )
            if attempt < max_attempts - 1:
                time.sleep(min(2 ** attempt, 8))
                continue
            raise last_error from exc

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else min(2 ** attempt, 16)
            except (TypeError, ValueError):
                delay = min(2 ** attempt, 16)
            last_error = RuntimeError(
                f"Dhan API rate limit (HTTP 429) on {path}: {response.text[:180]}"
            )
            if attempt < max_attempts - 1:
                time.sleep(max(delay, 1.0))
                continue
            raise last_error

        if response.status_code in transient_statuses:
            last_error = RuntimeError(
                f"Dhan API temporary server error (HTTP {response.status_code}) on {path}: "
                f"{response.text[:180]}"
            )
            if attempt < max_attempts - 1:
                time.sleep(min(2 ** attempt, 8))
                continue
            raise last_error

        if response.status_code >= 400:
            raise RuntimeError(
                f"Dhan API HTTP {response.status_code} on {path}: {response.text[:220]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(f"Dhan API returned non-JSON response on {path}") from exc
        if isinstance(data, dict) and str(data.get("status", "")).lower() == "failure":
            raise RuntimeError(
                str(data.get("remarks") or data.get("message") or data)[:220]
            )
        return data

    raise last_error or RuntimeError(f"Dhan API request failed on {path} after retries")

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

def get_dhan_history(symbol, days=5, interval="5"):
    security_id = _nse_security_id(symbol)
    now = datetime.now(IST)
    start = now - timedelta(days=max(2, min(int(days), 30)))
    payload = {
        "securityId": security_id, "exchangeSegment": "NSE_EQ", "instrument": "EQUITY",
        "interval": str(interval), "oi": False,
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

def _standard_mcx_contract_mask(symbols, root):
    """Match only the standard MCX symbol root, excluding named sub-products."""
    return symbols.astype("string").str.match(
        rf"^{re.escape(root)}(?:[-_0-9]|$)", na=False
    )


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
            # Match the actual standard contract root, not related products such
            # as GOLDTEN/GOLDGUINEA or similarly named commodity variants.
            standard_root = _standard_mcx_contract_mask(candidates["symbol"], root)
            candidates = candidates[standard_root & ~mini & ~micro]
        elif variant == "mini":
            candidates = candidates[mini & ~micro]
        else:
            candidates = candidates[micro]
        if not candidates.empty:
            row = candidates.sort_values("expiry").iloc[0]
            chosen.append({
                "Instrument": label, "Contract": row["SEM_TRADING_SYMBOL"], "Lot Size": int(float(row["SEM_LOT_UNITS"])),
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



_OPTION_CHAIN_LOCK = threading.Lock()
_LAST_OPTION_CHAIN_REQUEST_AT = 0.0
_OPTION_CHAIN_MIN_INTERVAL_SECONDS = 3.05


def _option_chain_post(path, payload):
    """Respect Dhan's one-unique-option-chain-request-per-three-seconds limit."""
    global _LAST_OPTION_CHAIN_REQUEST_AT
    with _OPTION_CHAIN_LOCK:
        wait_for = _OPTION_CHAIN_MIN_INTERVAL_SECONDS - (time.monotonic() - _LAST_OPTION_CHAIN_REQUEST_AT)
        if wait_for > 0:
            time.sleep(wait_for)
        try:
            return _post(path, payload)
        finally:
            _LAST_OPTION_CHAIN_REQUEST_AT = time.monotonic()


def get_mcx_option_expiries(underlying_security_id):
    """Return Dhan-listed MCX option expiries for the selected FUTCOM underlying."""
    response = _option_chain_post(
        "/optionchain/expirylist",
        {"UnderlyingScrip": int(underlying_security_id), "UnderlyingSeg": "MCX_COMM"},
    )
    data = response.get("data", [])
    if not isinstance(data, list):
        raise RuntimeError("Dhan MCX option expiry response has an unexpected format")
    return sorted(str(value) for value in data)


def get_mcx_option_chain(underlying_security_id, expiry):
    """Return live MCX option chain including Greeks, OI, volume and bid/ask."""
    response = _option_chain_post(
        "/optionchain",
        {"UnderlyingScrip": int(underlying_security_id), "UnderlyingSeg": "MCX_COMM", "Expiry": str(expiry)},
    )
    data = response.get("data", response)
    if not isinstance(data, dict) or not isinstance(data.get("oc"), dict):
        raise RuntimeError("Dhan MCX option-chain response has no strike data")
    return data


def get_mcx_option_metadata(security_id):
    """Resolve an active MCX OPTFUT contract's lot size and trading symbol."""
    frame = _instrument_master().copy()
    matches = frame[
        (frame["SEM_EXM_EXCH_ID"].str.upper() == "MCX")
        & (frame["SEM_INSTRUMENT_NAME"].str.upper() == "OPTFUT")
        & (frame["SEM_SMST_SECURITY_ID"].astype(str) == str(security_id))
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one MCX OPTFUT instrument-master match for {security_id}; found {len(matches)}")
    row = matches.iloc[0]
    lot_size = int(float(row["SEM_LOT_UNITS"]))
    if lot_size <= 0:
        raise RuntimeError("Dhan instrument master returned an invalid MCX option lot size")
    return {
        "Security ID": str(row["SEM_SMST_SECURITY_ID"]),
        "Contract": str(row["SEM_TRADING_SYMBOL"]),
        "Lot Size": lot_size,
        "Tick Size": float(row.get("SEM_TICK_SIZE") or 0.01),
    }


def get_mcx_option_history(security_id, interval="5", days=2):
    """Fetch intraday OHLCV for an active MCX OPTFUT option contract."""
    if str(interval) not in {"1", "5", "15", "25", "60"}:
        raise ValueError("Unsupported Dhan MCX option candle interval")
    now = datetime.now(IST)
    start = now - timedelta(days=max(1, min(int(days), 5)))
    payload = {
        "securityId": str(security_id), "exchangeSegment": "MCX_COMM",
        "instrument": "OPTFUT", "interval": str(interval), "oi": False,
        "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
        "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
    }
    response = _post("/charts/intraday", payload)
    data = response.get("data", response)
    if not isinstance(data, dict) or not data.get("timestamp"):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    keys = ("open", "high", "low", "close", "volume", "timestamp")
    if any(key not in data for key in keys):
        raise RuntimeError("Dhan MCX option intraday response is missing OHLCV fields")
    frame = pd.DataFrame({
        "Open": data["open"], "High": data["high"], "Low": data["low"],
        "Close": data["close"], "Volume": data["volume"],
    })
    ts = pd.to_datetime(pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True)
    frame.index = ts.tz_convert(IST)
    frame.index.name = "Timestamp"
    return frame.sort_index()


INDEX_SECURITY_IDS = {
    "NIFTY 50": "13",
    "BANK NIFTY": "25",
    "SENSEX": "51",
    "FINNIFTY": "27",
    "MIDCPNIFTY": "442",
}


def get_index_previous_close(index_name: str) -> float:
    """Fetch the most recent completed daily close before today's IST date."""
    if index_name not in INDEX_SECURITY_IDS:
        raise ValueError(f"Unsupported index: {index_name}")
    today = datetime.now(IST).date()
    start = today - timedelta(days=10)
    payload = {
        "securityId": INDEX_SECURITY_IDS[index_name],
        "exchangeSegment": "IDX_I",
        "instrument": "INDEX",
        "expiryCode": 0,
        "oi": False,
        "fromDate": start.strftime("%Y-%m-%d"),
        "toDate": today.strftime("%Y-%m-%d"),
    }
    response = _post("/charts/historical", payload)
    data = response.get("data", response)
    if not isinstance(data, dict) or not data.get("timestamp") or not data.get("close"):
        raise RuntimeError(f"Dhan daily history returned no previous close for {index_name}")
    timestamps = pd.to_datetime(
        pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True
    ).tz_convert(IST)
    closes = pd.to_numeric(pd.Series(data["close"]), errors="coerce")
    rows = pd.DataFrame({"date": timestamps.date, "close": closes})
    rows = rows[(rows["date"] < today) & rows["close"].notna() & (rows["close"] > 0)]
    if rows.empty:
        raise RuntimeError(f"No completed prior-session daily candle for {index_name}")
    return float(rows.iloc[-1]["close"])


def get_all_index_quotes():
    """Fetch LTP and session open for all five spot indices in one request."""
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
            previous_close_value = ohlc.get("close")
            if previous_close_value is None:
                # The intraday endpoint is not a reliable source for prior
                # sessions. Use Dhan's dedicated daily historical endpoint.
                previous_close_value = get_index_previous_close(name)
            previous_close = float(previous_close_value)
            if not all(value > 0 for value in (ltp, day_open, previous_close)):
                raise ValueError("non-positive LTP/open/previous close")
            direction = _classify_index_direction(ltp, day_open, previous_close)
            quotes[name] = {
                "ltp": ltp,
                "open": day_open,
                "previous_close": previous_close,
                "open_change_points": ltp - day_open,
                "open_change_pct": (ltp - day_open) / day_open * 100,
                "direction": direction,
                "reason": "LTP must clear both today's open and previous close",
            }
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            quotes[name] = {"direction": "UNAVAILABLE", "reason": "Invalid LTP/open values"}
    return quotes


def get_index_history(index_name: str, interval="5"):
    """Fetch current-session intraday OHLC candles for an index spot instrument.

    Index spot has no dependable traded-volume field, so this deliberately
    returns OHLC only and the index scanner never applies volume filters.
    """
    if index_name not in INDEX_SECURITY_IDS:
        raise ValueError(f"Unsupported index: {index_name}")
    now = datetime.now(IST)
    start = now - timedelta(days=5)
    payload = {
        "securityId": INDEX_SECURITY_IDS[index_name],
        "exchangeSegment": "IDX_I",
        "instrument": "INDEX",
        "interval": str(interval),
        "oi": False,
        "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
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

def get_index_option_expiries(index_name):
    """Return Dhan-listed option expiries for one NSE/BSE index."""
    if index_name not in INDEX_SECURITY_IDS:
        raise ValueError(f"Unsupported index: {index_name}")
    response = _option_chain_post(
        "/optionchain/expirylist",
        {"UnderlyingScrip": int(INDEX_SECURITY_IDS[index_name]), "UnderlyingSeg": "IDX_I"},
    )
    data = response.get("data", [])
    if not isinstance(data, list):
        raise RuntimeError("Dhan index-option expiry response has an unexpected format")
    return sorted(str(value) for value in data)


def get_index_option_chain(index_name, expiry):
    """Return live NSE/BSE index option chain with Greeks, OI, volume and bid/ask."""
    if index_name not in INDEX_SECURITY_IDS:
        raise ValueError(f"Unsupported index: {index_name}")
    response = _option_chain_post(
        "/optionchain",
        {
            "UnderlyingScrip": int(INDEX_SECURITY_IDS[index_name]),
            "UnderlyingSeg": "IDX_I",
            "Expiry": str(expiry),
        },
    )
    data = response.get("data", response)
    if not isinstance(data, dict) or not isinstance(data.get("oc"), dict):
        raise RuntimeError("Dhan index option-chain response has no strike data")
    return data


def get_index_option_metadata(index_name, security_id, expiry, strike, option_type):
    """Resolve an NSE/BSE OPTIDX contract and its lot/tick size from Dhan master."""
    if index_name not in INDEX_SECURITY_IDS:
        raise ValueError(f"Unsupported index: {index_name}")
    frame = _instrument_master()
    required = {
        "SEM_SMST_SECURITY_ID", "SEM_EXM_EXCH_ID", "SEM_INSTRUMENT_NAME",
        "SEM_EXPIRY_DATE", "SEM_STRIKE_PRICE", "SEM_OPTION_TYPE",
        "SEM_LOT_UNITS", "SEM_TRADING_SYMBOL",
    }
    if not required.issubset(frame.columns):
        raise RuntimeError("Dhan instrument master is missing index-option contract fields")
    exchange = "BSE" if index_name == "SENSEX" else "NSE"
    expiry_dates = pd.to_datetime(frame["SEM_EXPIRY_DATE"], errors="coerce").dt.date
    strikes = pd.to_numeric(frame["SEM_STRIKE_PRICE"], errors="coerce")
    matches = frame[
        (frame["SEM_EXM_EXCH_ID"].str.upper() == exchange)
        & (frame["SEM_INSTRUMENT_NAME"].str.upper() == "OPTIDX")
        & (frame["SEM_SMST_SECURITY_ID"].astype(str) == str(security_id))
        & (expiry_dates.astype(str) == str(expiry))
        & (strikes.sub(float(strike)).abs() < 0.000001)
        & (frame["SEM_OPTION_TYPE"].str.upper() == str(option_type).upper())
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {exchange} OPTIDX instrument-master match for {security_id}; found {len(matches)}"
        )
    row = matches.iloc[0]
    lot_size = int(float(row["SEM_LOT_UNITS"]))
    tick_size = float(row.get("SEM_TICK_SIZE") or 0.05)
    if lot_size <= 0 or tick_size <= 0:
        raise RuntimeError("Dhan instrument master returned an invalid index-option lot or tick size")
    return {
        "Security ID": str(row["SEM_SMST_SECURITY_ID"]),
        "Contract": str(row["SEM_TRADING_SYMBOL"]),
        "Lot Size": lot_size,
        "Tick Size": tick_size,
        "Exchange": exchange,
    }


def get_index_option_history(index_name, security_id, interval="5", days=2):
    """Fetch intraday OHLCV for one NSE/BSE OPTIDX contract."""
    if index_name not in INDEX_SECURITY_IDS:
        raise ValueError(f"Unsupported index: {index_name}")
    if str(interval) not in {"1", "5", "15", "25", "60"}:
        raise ValueError("Unsupported Dhan index-option candle interval")
    now = datetime.now(IST)
    start = now - timedelta(days=max(1, min(int(days), 5)))
    exchange_segment = "BSE_FNO" if index_name == "SENSEX" else "NSE_FNO"
    response = _post(
        "/charts/intraday",
        {
            "securityId": str(security_id),
            "exchangeSegment": exchange_segment,
            "instrument": "OPTIDX",
            "interval": str(interval),
            "oi": False,
            "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
            "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    data = response.get("data", response)
    if not isinstance(data, dict) or not data.get("timestamp"):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    keys = ("open", "high", "low", "close", "volume", "timestamp")
    if any(key not in data for key in keys):
        raise RuntimeError("Dhan index-option intraday response is missing OHLCV fields")
    frame = pd.DataFrame({
        "Open": data["open"], "High": data["high"], "Low": data["low"],
        "Close": data["close"], "Volume": data["volume"],
    })
    timestamps = pd.to_datetime(pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True)
    frame.index = timestamps.tz_convert(IST)
    frame.index.name = "Timestamp"
    return frame.sort_index()


def get_nifty_front_future_contract():
    """Resolve the nearest active NSE NIFTY FUTIDX contract from Dhan's master."""
    frame = _instrument_master().copy()
    required = {"SEM_SMST_SECURITY_ID", "SEM_EXM_EXCH_ID", "SEM_INSTRUMENT_NAME",
                "SEM_TRADING_SYMBOL", "SEM_EXPIRY_DATE", "SEM_LOT_UNITS"}
    if not required.issubset(frame.columns):
        raise RuntimeError("Dhan instrument master is missing NIFTY futures fields")
    expiry = pd.to_datetime(frame["SEM_EXPIRY_DATE"], errors="coerce").dt.date
    symbol = frame["SEM_TRADING_SYMBOL"].astype("string").str.upper()
    matches = frame[
        (frame["SEM_EXM_EXCH_ID"].str.upper() == "NSE")
        & (frame["SEM_INSTRUMENT_NAME"].str.upper() == "FUTIDX")
        & symbol.str.match(r"^NIFTY(?:\\s|[-_0-9]|$)", na=False)
        & expiry.notna() & (expiry >= datetime.now(IST).date())
    ].copy()
    if matches.empty:
        raise RuntimeError("No active NIFTY FUTIDX contract found in Dhan instrument master")
    matches["resolved_expiry"] = expiry.loc[matches.index]
    row = matches.sort_values("resolved_expiry").iloc[0]
    lot_size = int(float(row["SEM_LOT_UNITS"]))
    if lot_size <= 0:
        raise RuntimeError("Dhan returned an invalid NIFTY futures lot size")
    return {
        "Security ID": str(row["SEM_SMST_SECURITY_ID"]),
        "Contract": str(row["SEM_TRADING_SYMBOL"]),
        "Expiry": row["resolved_expiry"].isoformat(),
        "Lot Size": lot_size,
    }


def get_nifty_future_history(security_id, interval="5", days=5):
    """Fetch NIFTY FUTIDX OHLCV and OI candles; never substitutes spot volume."""
    if str(interval) not in {"1", "5", "15"}:
        raise ValueError("NIFTY futures history supports 1, 5 or 15 minute candles")
    now = datetime.now(IST)
    start = now - timedelta(days=max(2, min(int(days), 10)))
    response = _post(
        "/charts/intraday",
        {
            "securityId": str(security_id),
            "exchangeSegment": "NSE_FNO",
            "instrument": "FUTIDX",
            "interval": str(interval),
            "oi": True,
            "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
            "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    data = response.get("data", response)
    if not isinstance(data, dict) or not data.get("timestamp"):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "OI"])
    keys = ("open", "high", "low", "close", "volume", "timestamp")
    if any(key not in data for key in keys):
        raise RuntimeError("Dhan NIFTY futures response is missing OHLCV fields")
    frame = pd.DataFrame({
        "Open": data["open"], "High": data["high"], "Low": data["low"],
        "Close": data["close"], "Volume": data["volume"],
    })
    oi_values = data.get("oi") or data.get("open_interest")
    if oi_values is not None and len(oi_values) == len(frame):
        frame["OI"] = pd.to_numeric(pd.Series(oi_values), errors="coerce").values
    else:
        frame["OI"] = float("nan")
    timestamps = pd.to_datetime(
        pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True
    )
    frame.index = timestamps.tz_convert(IST)
    frame.index.name = "Timestamp"
    return frame.sort_index()
