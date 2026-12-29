from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dhan_data import (
    INDEX_SECURITY_IDS,
    _instrument_master,
    _option_chain_post,
    _post,
    get_all_index_quotes,
    get_index_history,
)
from scanner_logic import (
    calculate_option_position_size,
    detect_reversal_setup,
    select_mcx_option_contract,
    valid_stop_for_direction,
)

IST = ZoneInfo("Asia/Kolkata")
RISK_BUDGET = 2000
MIN_EXPIRY_DAYS = 7
INDEX_NAMES = list(INDEX_SECURITY_IDS)


st.set_page_config(page_title="NSE Index Options", page_icon="📊", layout="wide")
st.title("NSE INDEX OPTIONS · CE / PE")
st.caption(
    "Completed 5-minute spot-index reversal → liquid ATM/ITM option → premium-based "
    "entry, structural stop-loss and 1:2 target. Suggestions only; no orders are placed."
)


@st.cache_data(ttl=60, show_spinner=False)
def load_spot_candles(index_name: str) -> pd.DataFrame:
    frame = get_index_history(index_name, interval="5")
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    frame = frame.copy()
    frame.index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    frame = frame[required].apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    prices = frame[required]
    if (
        prices.empty
        or not prices.index.is_unique
        or (prices <= 0).any().any()
        or (prices["High"] < prices[["Open", "Close"]].max(axis=1)).any()
        or (prices["Low"] > prices[["Open", "Close"]].min(axis=1)).any()
        or (prices["High"] < prices["Low"]).any()
    ):
        return pd.DataFrame()
    now = pd.Timestamp.now(tz=IST)
    return frame[(frame.index + pd.Timedelta(minutes=5)) <= now]


@st.cache_data(ttl=300, show_spinner=False)
def load_option_expiries(underlying_id: str) -> list[str]:
    response = _option_chain_post(
        "/optionchain/expirylist",
        {"UnderlyingScrip": int(underlying_id), "UnderlyingSeg": "IDX_I"},
    )
    data = response.get("data", [])
    if not isinstance(data, list):
        raise RuntimeError("Dhan returned an invalid index-option expiry list")
    return sorted(str(value) for value in data)


@st.cache_data(ttl=60, show_spinner=False)
def load_option_chain(underlying_id: str, expiry: str) -> dict:
    response = _option_chain_post(
        "/optionchain",
        {"UnderlyingScrip": int(underlying_id), "UnderlyingSeg": "IDX_I", "Expiry": expiry},
    )
    data = response.get("data", response)
    if not isinstance(data, dict) or not isinstance(data.get("oc"), dict):
        raise RuntimeError("Dhan returned no option-chain strike data")
    return data


@st.cache_data(ttl=60, show_spinner=False)
def _bse_index_option_ids() -> set[str]:
    """Return selected BSE index-option security IDs from the instrument master."""
    master = _instrument_master()
    if not {"SEM_SMST_SECURITY_ID", "SEM_EXM_EXCH_ID", "SEM_INSTRUMENT_NAME"}.issubset(master.columns):
        return set()
    rows = master[(master["SEM_EXM_EXCH_ID"].str.upper() == "BSE") & (master["SEM_INSTRUMENT_NAME"].str.upper() == "OPTIDX")]
    return set(rows["SEM_SMST_SECURITY_ID"].astype(str))


@st.cache_data(ttl=60, show_spinner=False)
def load_option_candles(security_id: str) -> pd.DataFrame:
    now = datetime.now(IST)
    start = now - pd.Timedelta(days=2)
    response = _post(
        "/charts/intraday",
        {
            "securityId": str(security_id),
            "exchangeSegment": "BSE_FNO" if security_id in _bse_index_option_ids() else "NSE_FNO",
            "instrument": "OPTIDX",
            "interval": "5",
            "oi": False,
            "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
            "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    data = response.get("data", response)
    keys = ("open", "high", "low", "close", "volume", "timestamp")
    if not isinstance(data, dict) or not data.get("timestamp"):
        return pd.DataFrame()
    if any(key not in data for key in keys):
        raise RuntimeError("Dhan index-option candles are missing OHLCV fields")
    frame = pd.DataFrame({
        "Open": data["open"], "High": data["high"], "Low": data["low"],
        "Close": data["close"], "Volume": data["volume"],
    })
    timestamps = pd.to_datetime(pd.to_numeric(data["timestamp"], errors="coerce"), unit="s", utc=True)
    frame.index = timestamps.tz_convert(IST)
    frame.index.name = "Timestamp"
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    if frame.empty or not frame.index.is_unique:
        return pd.DataFrame()
    return frame[(frame.index + pd.Timedelta(minutes=5)) <= pd.Timestamp.now(tz=IST)]


@st.cache_data(ttl=300, show_spinner=False)
def load_option_metadata(index_name: str, security_id: str, expiry: str, strike: float, option_type: str) -> dict:
    master = _instrument_master()
    required = {
        "SEM_SMST_SECURITY_ID", "SEM_EXM_EXCH_ID", "SEM_INSTRUMENT_NAME",
        "SEM_EXPIRY_DATE", "SEM_STRIKE_PRICE", "SEM_OPTION_TYPE",
        "SEM_LOT_UNITS", "SEM_TRADING_SYMBOL",
    }
    if not required.issubset(master.columns):
        raise RuntimeError("Dhan instrument master is missing OPTIDX contract fields")
    expiry_dates = pd.to_datetime(master["SEM_EXPIRY_DATE"], errors="coerce").dt.date
    strikes = pd.to_numeric(master["SEM_STRIKE_PRICE"], errors="coerce")
    matches = master[
        (master["SEM_EXM_EXCH_ID"].str.upper() == ("BSE" if index_name == "SENSEX" else "NSE"))
        & (master["SEM_INSTRUMENT_NAME"].str.upper() == "OPTIDX")
        & (master["SEM_SMST_SECURITY_ID"].astype(str) == str(security_id))
        & (expiry_dates.astype(str) == str(expiry))
        & (strikes.sub(float(strike)).abs() < 0.000001)
        & (master["SEM_OPTION_TYPE"].str.upper() == option_type)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one NSE OPTIDX master row; found {len(matches)}")
    row = matches.iloc[0]
    lot_size = int(float(row["SEM_LOT_UNITS"]))
    tick_size = float(row.get("SEM_TICK_SIZE") or 0.05)
    if lot_size <= 0 or tick_size <= 0:
        raise RuntimeError("Dhan returned invalid index-option lot or tick size")
    return {
        "symbol": str(row["SEM_TRADING_SYMBOL"]),
        "lot_size": lot_size,
        "tick_size": tick_size,
    }


def _round_tick(value: float, tick: float) -> float:
    return round(round(float(value) / tick) * tick, 2)


def scan_spot_signal(index_name: str, market_direction: str) -> dict:
    now = datetime.now(IST)
    result = {"Index": index_name, "Signal": "NO SIGNAL", "Reason": "No completed reversal setup"}
    if not (time(9, 15) <= now.time().replace(tzinfo=None) < time(15, 30)):
        result.update(Signal="OUTSIDE SESSION", Reason="NSE index session is 09:15–15:30 IST")
        return result
    try:
        candles = load_spot_candles(index_name)
    except Exception as exc:
        result.update(Signal="NO DATA", Reason=f"Spot history error: {type(exc).__name__}: {str(exc)[:140]}")
        return result
    if candles.empty:
        result.update(Signal="NO DATA", Reason="No valid completed 5-minute spot candles")
        return result
    today = candles[[stamp.date() == now.date() for stamp in candles.index]]
    if today.empty or today.index[0].time().replace(tzinfo=None) != time(9, 15):
        result.update(Signal="FILTERED", Reason="09:15 opening candle missing; today's-open alignment cannot be checked")
        return result
    if len(today) < 5:
        result.update(Signal="NO DATA", Reason="At least five completed 5-minute candles are required")
        return result
    recent = today.iloc[-5:]
    if any((recent.index[i] - recent.index[i - 1]) != pd.Timedelta(minutes=5) for i in range(1, len(recent))):
        result.update(Signal="FILTERED", Reason="Recent reversal context contains a missing 5-minute candle")
        return result
    setup = detect_reversal_setup(today.iloc[-4], today.iloc[-3], today.iloc[-2], today.iloc[-1])
    if setup is None:
        return result
    pattern, direction, spot_stop, reason = setup
    spot_entry = float(today["Close"].iloc[-1])
    spot_open = float(today["Open"].iloc[0])
    if direction == "BUY" and market_direction != "BULLISH":
        result.update(Signal="FILTERED", Reason=f"Bullish setup blocked by index quote direction: {market_direction}")
        return result
    if direction == "SELL" and market_direction != "BEARISH":
        result.update(Signal="FILTERED", Reason=f"Bearish setup blocked by index quote direction: {market_direction}")
        return result
    if (direction == "BUY" and spot_entry <= spot_open) or (direction == "SELL" and spot_entry >= spot_open):
        result.update(Signal="FILTERED", Reason="Spot reversal close is on the wrong side of today's open")
        return result
    if not valid_stop_for_direction(direction, spot_entry, spot_stop):
        result.update(Signal="INVALID SETUP", Reason="Spot pattern stop is invalid")
        return result
    result.update({
        "Signal": direction, "Pattern": pattern, "Spot Entry": spot_entry,
        "Spot Stop": float(spot_stop), "Signal End": today.index[-1] + pd.Timedelta(minutes=5),
        "Reason": reason,
    })
    return result


def build_option_suggestion(index_name: str, spot_signal: dict) -> dict:
    direction = spot_signal.get("Signal")
    output = {"Index": index_name, "Status": "REJECTED", "Reason": "No qualified spot-index signal"}
    if direction not in ("BUY", "SELL"):
        return output
    underlying_id = INDEX_SECURITY_IDS[index_name]
    expiries = load_option_expiries(underlying_id)
    today = datetime.now(IST).date()
    eligible = []
    for value in expiries:
        expiry_date = pd.to_datetime(value, errors="coerce")
        if pd.notna(expiry_date) and (expiry_date.date() - today).days >= MIN_EXPIRY_DAYS:
            eligible.append((expiry_date.date(), str(value)))
    if not eligible:
        output["Reason"] = f"No listed index-option expiry with at least {MIN_EXPIRY_DAYS} calendar days remaining"
        return output
    expiry = min(eligible)[1]
    chain = load_option_chain(underlying_id, expiry)
    selection = select_mcx_option_contract(chain, direction)
    if selection is None:
        output.update(Expiry=expiry, Reason="No ATM/ITM CE/PE passed the liquidity, spread, Delta and Theta filters")
        return output
    metadata = load_option_metadata(index_name, selection["security_id"], expiry, selection["strike"], selection["option_type"])
    option_candles = load_option_candles(selection["security_id"])
    signal_end = pd.Timestamp(spot_signal["Signal End"])
    if signal_end.tzinfo is None:
        signal_end = signal_end.tz_localize(IST)
    else:
        signal_end = signal_end.tz_convert(IST)
    eligible_candles = option_candles[(option_candles.index + pd.Timedelta(minutes=5)) <= signal_end]
    if eligible_candles.empty:
        output.update(Expiry=expiry, **{"Option Contract": metadata["symbol"]},
                      Reason="No completed option candle at or before the spot signal time")
        return output
    if eligible_candles.index[-1] + pd.Timedelta(minutes=5) < signal_end - pd.Timedelta(minutes=10):
        output.update(Expiry=expiry, **{"Option Contract": metadata["symbol"]},
                      Reason="Selected option candle data is more than 10 minutes stale")
        return output
    recent = eligible_candles.tail(3)
    entry = float(eligible_candles["Close"].iloc[-1])
    stop = float(recent["Low"].min())
    if not valid_stop_for_direction("BUY", entry, stop):
        output.update(Expiry=expiry, **{"Option Contract": metadata["symbol"]},
                      Reason="Last three completed option candles do not give a valid premium stop below entry")
        return output
    tick = metadata["tick_size"]
    entry, stop = _round_tick(entry, tick), _round_tick(stop, tick)
    lots, quantity, one_lot_risk = calculate_option_position_size(entry, stop, metadata["lot_size"], RISK_BUDGET)
    if lots < 1:
        output.update(
            Expiry=expiry, **{"Option Contract": metadata["symbol"], "Entry": entry, "Stop Loss": stop,
                              "Lot Size": metadata["lot_size"], "One Lot Risk (₹)": round(one_lot_risk or 0, 2)},
            Reason=f"One lot exceeds the ₹{RISK_BUDGET:,} planned-risk budget",
        )
        return output
    risk = entry - stop
    output.update({
        "Status": "READY", "Expiry": expiry, "Option Contract": metadata["symbol"],
        "Option Type": selection["option_type"], "Strike": selection["strike"],
        "Entry": entry, "Stop Loss": stop, "Target": _round_tick(entry + 2 * risk, tick),
        "Lot Size": metadata["lot_size"], "Lots": lots, "Quantity": quantity,
        "Planned Risk (₹)": round(risk * quantity, 2), "Premium Outlay (₹)": round(entry * quantity, 2),
        "Delta": round(selection["delta"], 3), "Theta": round(selection["theta"], 3),
        "IV": round(selection["iv"], 2), "Volume": selection["volume"], "OI": selection["oi"],
        "Spread %": round(selection["spread_pct"], 2), "Signal Time (IST)": signal_end.strftime("%d %b %Y %H:%M"),
        "Spot Pattern": spot_signal.get("Pattern"),
        "Reason": "Spot reversal sets CE/PE direction; option premium candles set entry, structural SL and 1:2 target",
    })
    return output


try:
    quotes = get_all_index_quotes()
except Exception as exc:
    st.error(f"Could not load Dhan index quotes: {type(exc).__name__}: {exc}")
    st.stop()

rows = []
progress = st.progress(0)
status = st.empty()
for number, index_name in enumerate(INDEX_NAMES, start=1):
    status.caption(f"Checking {index_name} ({number}/{len(INDEX_NAMES)})…")
    quote = quotes.get(index_name, {})
    signal = scan_spot_signal(index_name, quote.get("direction", "UNAVAILABLE"))
    if signal.get("Signal") in ("BUY", "SELL"):
        try:
            suggestion = build_option_suggestion(index_name, signal)
        except Exception as exc:
            suggestion = {"Index": index_name, "Status": "ERROR",
                          "Reason": f"{type(exc).__name__}: {str(exc)[:180]}"}
        suggestion["Spot Signal"] = signal["Signal"]
        suggestion["Spot Entry"] = round(signal["Spot Entry"], 2)
        suggestion["Spot Pattern"] = signal.get("Pattern")
        rows.append(suggestion)
    elif signal.get("Signal") not in ("NO SIGNAL",):
        rows.append({"Index": index_name, "Status": signal["Signal"], "Reason": signal.get("Reason")})
    progress.progress(number / len(INDEX_NAMES))
status.empty()
progress.empty()

if not rows:
    st.info("No qualified index reversal signals right now. Option contracts are evaluated only after a completed spot-index signal.")
else:
    frame = pd.DataFrame(rows)
    ready = frame[frame["Status"] == "READY"] if "Status" in frame else pd.DataFrame()
    if not ready.empty:
        st.success(f"{len(ready)} index option suggestion(s) passed all checks")
        st.dataframe(ready, use_container_width=True, hide_index=True)
    rejected = frame[frame["Status"] != "READY"] if "Status" in frame else frame
    if not rejected.empty:
        st.markdown("#### Filtered / unavailable")
        st.dataframe(rejected, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Risk controls: minimum 7 calendar days to expiry, ATM/ITM contracts only, two-sided quotes, "
    "liquidity/Greeks filters, completed option candles, maximum ₹2,000 planned loss and whole-lot sizing. "
    "Live quotes, slippage, gaps and charges can cause actual losses to exceed the estimate. "
    "For screening and education only; not investment advice and no orders are placed."
)
