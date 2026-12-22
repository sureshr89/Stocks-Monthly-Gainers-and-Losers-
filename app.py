from __future__ import annotations

from datetime import date
from io import StringIO
import os
import time
import json

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India | Market Data", page_icon="📈", layout="wide")

NIFTY500_URL = os.getenv(
    "NIFTY500_CSV_URL",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
)
CACHE_TTL = 900
BATCH_SIZE = 50


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_universe() -> pd.DataFrame:
    response = requests.get(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
    response.raise_for_status()
    source = pd.read_csv(StringIO(response.text))
    normalized = {str(c).strip().lower(): c for c in source.columns}
    symbol_col = normalized.get("symbol") or normalized.get("ticker")
    name_col = normalized.get("company name") or normalized.get("companyname") or normalized.get("name")
    if not symbol_col:
        raise ValueError("Nifty 500 CSV does not have a Symbol column.")

    universe = pd.DataFrame()
    universe["Symbol"] = source[symbol_col].astype(str).str.strip().str.upper()
    universe["Company"] = source[name_col].astype(str).str.strip() if name_col else universe["Symbol"]
    universe = universe[universe["Symbol"].str.fullmatch(r"[A-Z0-9&-]+", na=False)].drop_duplicates("Symbol")
    universe["Yahoo Ticker"] = universe["Symbol"] + ".NS"
    return universe.reset_index(drop=True)



import numpy as np

@st.cache_data(ttl=600, show_spinner=False)
def download_daily(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    out = {}
    for start in range(0, len(tickers), 50):
        batch = list(tickers[start:start + 50])
        data = yf.download(batch, period="3mo", interval="1d", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=25)
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            for ticker in batch:
                if ticker in data.columns.get_level_values(0):
                    out[ticker] = data[ticker].dropna(how="all")
        elif len(batch) == 1:
            out[batch[0]] = data.dropna(how="all")
    return out


@st.cache_data(ttl=300, show_spinner=False)
def download_hourly(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    out = {}
    for start in range(0, len(tickers), 40):
        batch = list(tickers[start:start + 40])
        data = yf.download(batch, period="60d", interval="60m", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=30)
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            for ticker in batch:
                if ticker in data.columns.get_level_values(0):
                    out[ticker] = data[ticker].dropna(how="all")
        elif len(batch) == 1:
            out[batch[0]] = data.dropna(how="all")
        time.sleep(0.2)
    return out


@st.cache_data(ttl=25, show_spinner=False)
def download_minute(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    out = {}
    for start in range(0, len(tickers), 40):
        batch = list(tickers[start:start + 40])
        data = yf.download(batch, period="1d", interval="1m", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=30,
                           prepost=False)
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            for ticker in batch:
                if ticker in data.columns.get_level_values(0):
                    out[ticker] = data[ticker].dropna(how="all")
        elif len(batch) == 1:
            out[batch[0]] = data.dropna(how="all")
        time.sleep(0.2)
    return out


def clean_frame(frame):
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
    return frame.sort_index().dropna(subset=["Open", "High", "Low", "Close"])


def get_swing_levels(hourly):
    """Return prior 1H and 4H pivot levels at least seven calendar days old."""
    if hourly is None or len(hourly) < 30:
        return []
    h = clean_frame(hourly)
    cutoff = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None) - pd.Timedelta(days=7)
    levels = []
    for timeframe, bars in [("1H", h), ("4H", h.resample("4h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["High", "Low"]))]:
        if len(bars) < 7:
            continue
        highs, lows = bars["High"].astype(float), bars["Low"].astype(float)
        for i in range(2, len(bars) - 2):
            stamp = pd.Timestamp(bars.index[i])
            if stamp > cutoff:
                continue
            hi, lo = float(highs.iloc[i]), float(lows.iloc[i])
            if hi >= max(highs.iloc[i-2:i+3]) and hi > max(highs.iloc[i-2:i]) and hi > max(highs.iloc[i+1:i+3]):
                levels.append({"side": "HIGH", "level": hi, "time": stamp, "tf": timeframe})
            if lo <= min(lows.iloc[i-2:i+3]) and lo < min(lows.iloc[i-2:i]) and lo < min(lows.iloc[i+1:i+3]):
                levels.append({"side": "LOW", "level": lo, "time": stamp, "tf": timeframe})
    # Merge near-identical levels, keeping the strongest / most recent timeframe label.
    unique = []
    for item in sorted(levels, key=lambda x: x["time"], reverse=True):
        if not any(x["side"] == item["side"] and abs(x["level"] / item["level"] - 1) < 0.0015 for x in unique):
            unique.append(item)
    return unique


def analyse_symbol(ticker, hourly, minute, ltp):
    levels = get_swing_levels(hourly)
    if not levels:
        return None, None
    if minute is None or minute.empty:
        return None, None
    m = clean_frame(minute)
    # Build 3-minute candles from Yahoo 1-minute bars.
    bars = m.resample("3min", origin="start_day", offset="15h30min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Open", "High", "Low", "Close"])
    if len(bars) < 2:
        return None, None
    # Ignore the currently-forming 3-minute candle.
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    if (now.minute % 3) != 0 or now.second > 5:
        bars = bars.iloc[:-1]
    if len(bars) < 2:
        return None, None
    prev, cur = bars.iloc[-2], bars.iloc[-1]
    found = {"BUY": None, "SELL": None}
    for level in levels:
        price = float(level["level"])
        if level["side"] == "LOW":
            swept = float(cur["Low"]) < price
            reclaimed = float(cur["Close"]) > price
            structure = float(cur["Close"]) > float(prev["High"])
            if swept:
                state = "CONFIRMED" if reclaimed and structure else ("WAIT" if reclaimed else "SWEEP DETECTED")
                candidate = {**level, "state": state, "ltp": ltp, "sweep_extreme": float(cur["Low"]),
                             "entry": float(cur["Close"]), "sl": float(cur["Low"]) * 0.999}
                if found["BUY"] is None or level["time"] > found["BUY"]["time"]:
                    found["BUY"] = candidate
        else:
            swept = float(cur["High"]) > price
            reclaimed = float(cur["Close"]) < price
            structure = float(cur["Close"]) < float(prev["Low"])
            if swept:
                state = "CONFIRMED" if reclaimed and structure else ("WAIT" if reclaimed else "SWEEP DETECTED")
                candidate = {**level, "state": state, "ltp": ltp, "sweep_extreme": float(cur["High"]),
                             "entry": float(cur["Close"]), "sl": float(cur["High"]) * 1.001}
                if found["SELL"] is None or level["time"] > found["SELL"]["time"]:
                    found["SELL"] = candidate
    return found["BUY"], found["SELL"]


def trade_row(item, symbol, company):
    entry, sl = item["entry"], item["sl"]
    risk = abs(entry - sl)
    if risk <= 0 or entry <= 0:
        return None
    target = entry + 2 * risk if item["side"] == "BUY" else entry - 2 * risk
    qty = int(2000 // entry)
    return {"Stock": symbol, "Company": company, "Level TF": item["tf"],
            "Old swing level": round(item["level"], 2), "Level date": item["time"].strftime("%d-%b-%Y"),
            "Tests": "Sweep", "LTP": round(item["ltp"], 2), "Alert": item["state"],
            "Entry (3m close)": round(entry, 2), "Stop-loss": round(sl, 2),
            "Target (1:2)": round(target, 2), "Qty (₹2,000 value)": qty,
            "Position value ₹": round(qty * entry, 2), "Yahoo ticker": item.get("ticker", "")}


# Refresh frequently during NSE cash-market hours.
now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
market_open = now_ist.weekday() < 5 and (now_ist.hour, now_ist.minute) >= (9, 15) and (now_ist.hour, now_ist.minute) <= (15, 30)
if now_ist.weekday() < 5:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=30_000 if market_open else 180_000, limit=None, key="trademind_sweep_refresh")

st.title("📊 TradeMind India | Liquidity Sweep Alerts")
st.caption("Nifty 500 · High-liquidity stocks · Older 1H/4H swing levels · 3-minute reversal confirmation")
with st.sidebar:
    st.header("Liquidity selection")
    top_n = st.slider("Scan highest-liquidity stocks", 25, 200, 100, 25)
    min_avg_value_crore = st.number_input("Minimum 20-day average traded value (₹ crore)", 0.0, 10000.0, 10.0, 1.0)
    refresh = st.button("🔄 Refresh now", use_container_width=True)
    st.caption("Stocks are ranked by 20-day average traded value. Only the highest-liquidity selection is scanned.")
if refresh:
    load_universe.clear()
    download_daily.clear()
    download_hourly.clear()
    download_minute.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 and ranking by liquidity…"):
        universe = load_universe()
        daily = download_daily(tuple(universe["Yahoo Ticker"]))
        liquidity_rows = []
        for symbol, company, ticker in universe.itertuples(index=False, name=None):
            frame = daily.get(ticker)
            if frame is None or frame.empty or "Volume" not in frame:
                continue
            d = clean_frame(frame)
            recent = d.tail(20)
            avg_value = float((recent["Close"].astype(float) * recent["Volume"].astype(float)).mean())
            if avg_value >= min_avg_value_crore * 10_000_000:
                liquidity_rows.append({"Symbol": symbol, "Company": company, "Ticker": ticker,
                                       "20D Avg Traded Value ₹": avg_value})
        liquid = pd.DataFrame(liquidity_rows).sort_values("20D Avg Traded Value ₹", ascending=False).head(top_n) if liquidity_rows else pd.DataFrame()
    if liquid.empty:
        st.warning("No Nifty 500 stocks passed the liquidity filter. Lower the minimum traded-value threshold.")
        st.stop()
    tickers = tuple(liquid["Ticker"].tolist())
    with st.spinner(f"Scanning {len(tickers)} highest-liquidity stocks for older swing levels and 3-minute sweeps…"):
        hourly_data = download_hourly(tickers)
        minute_data = download_minute(tickers) if market_open else {}
    buy_rows, sell_rows = [], []
    for item in liquid.itertuples(index=False):
        buy, sell = analyse_symbol(item.Ticker, hourly_data.get(item.Ticker), minute_data.get(item.Ticker),
                                   float(daily[item.Ticker]["Close"].dropna().iloc[-1]))
        for side, signal in [("BUY", buy), ("SELL", sell)]:
            if signal:
                signal["side"] = side
                signal["ticker"] = item.Ticker
                row = trade_row(signal, item.Symbol, item.Company)
                if row:
                    (buy_rows if side == "BUY" else sell_rows).append(row)
except Exception as error:
    st.error(f"Unable to scan market data: {error}")
    st.info("Yahoo Finance is an unofficial free feed and may delay, omit or rate-limit intraday bars. Verify all prices with your broker.")
    st.stop()

buy_df, sell_df = pd.DataFrame(buy_rows), pd.DataFrame(sell_rows)
st.markdown("""
<style>
@keyframes sweep-green { 0%,100% {background:#063b20;color:#d9ffe8;} 50% {background:#00b85a;color:white;} }
@keyframes sweep-red { 0%,100% {background:#4a1015;color:#ffe0e0;} 50% {background:#e32636;color:white;} }
.sweep-buy {animation:sweep-green 1s infinite; padding:7px 10px; border-radius:7px; font-weight:800; display:inline-block;}
.sweep-sell {animation:sweep-red 1s infinite; padding:7px 10px; border-radius:7px; font-weight:800; display:inline-block;}
</style>
""", unsafe_allow_html=True)
a, b = st.columns(2)
with a:
    st.subheader("🟢 BUY SIDE — Old swing-low sweep")
    st.caption("Price sweeps below an older swing low. Wait for 3-minute reclaim and break above previous candle high.")
    if buy_df.empty:
        st.info("No BUY-side sweep detected in the latest completed 3-minute candle.")
    else:
        st.markdown('<span class="sweep-buy">🟢 BUY SWEEP ALERT</span>', unsafe_allow_html=True)
        st.dataframe(buy_df.drop(columns=["Yahoo ticker"], errors="ignore"), use_container_width=True, hide_index=True)
with b:
    st.subheader("🔴 SELL SIDE — Old swing-high sweep")
    st.caption("Price sweeps above an older swing high. Wait for 3-minute reclaim and break below previous candle low.")
    if sell_df.empty:
        st.info("No SELL-side sweep detected in the latest completed 3-minute candle.")
    else:
        st.markdown('<span class="sweep-sell">🔴 SELL SWEEP ALERT</span>', unsafe_allow_html=True)
        st.dataframe(sell_df.drop(columns=["Yahoo ticker"], errors="ignore"), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Scanner rules")
st.markdown("""
- Nifty 500 universe, ranked by **20-day average traded value**; default scan is the top 100 liquid stocks.
- Older swing highs/lows are detected on **1-hour and 4-hour** bars and must be at least **7 calendar days old**.
- A sweep alert is generated when the latest completed 3-minute candle trades beyond an older level.
- **WAIT** means price reclaimed the level but has not broken the previous 3-minute candle structure.
- **CONFIRMED** requires a close back inside the level and a break of the previous 3-minute candle high/low.
- Position value is capped near **₹2,000**; target is **2R** and stop is beyond the sweep extreme.
""")
st.warning("Data limitation: Yahoo Finance is an unofficial feed. Its 1-minute bars may be delayed, incomplete or unavailable for some symbols. The app refreshes every 30 seconds during NSE hours but this is not guaranteed exchange-real-time data. Confirm prices with your broker.")
st.caption("For education and screening only. Signals are not guaranteed reversals. No orders are placed.")
