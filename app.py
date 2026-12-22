from __future__ import annotations

from io import StringIO
import os
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India | 15-Min Breakouts", page_icon="📈", layout="wide")

NIFTY500_URL = os.getenv("NIFTY500_CSV_URL", "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv")


@st.cache_data(ttl=3600, show_spinner=False)
def load_universe():
    response = requests.get(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
    response.raise_for_status()
    source = pd.read_csv(StringIO(response.text))
    cols = {str(c).strip().lower(): c for c in source.columns}
    symbol_col = cols.get("symbol")
    name_col = cols.get("company name") or cols.get("companyname") or cols.get("name")
    if not symbol_col:
        raise ValueError("Nifty 500 list is missing its Symbol column.")
    result = pd.DataFrame({
        "Symbol": source[symbol_col].astype(str).str.strip().str.upper(),
        "Company": source[name_col].astype(str).str.strip() if name_col else source[symbol_col].astype(str),
    })
    result = result[result["Symbol"].str.fullmatch(r"[A-Z0-9&-]+", na=False)].drop_duplicates("Symbol")
    result["Ticker"] = result["Symbol"] + ".NS"
    return result.reset_index(drop=True)


@st.cache_data(ttl=600, show_spinner=False)
def download_daily(tickers):
    result = {}
    for start in range(0, len(tickers), 50):
        batch = list(tickers[start:start + 50])
        data = yf.download(batch, period="1mo", interval="1d", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=25)
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            for ticker in batch:
                if ticker in data.columns.get_level_values(0):
                    result[ticker] = data[ticker].dropna(how="all")
        elif len(batch) == 1:
            result[batch[0]] = data.dropna(how="all")
    return result


@st.cache_data(ttl=180, show_spinner=False)
def download_15m(tickers):
    result = {}
    for start in range(0, len(tickers), 40):
        batch = list(tickers[start:start + 40])
        data = yf.download(batch, period="60d", interval="15m", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=30,
                           prepost=False)
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            for ticker in batch:
                if ticker in data.columns.get_level_values(0):
                    result[ticker] = data[ticker].dropna(how="all")
        elif len(batch) == 1:
            result[batch[0]] = data.dropna(how="all")
        time.sleep(0.15)
    return result


def clean_frame(frame):
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
    return frame.sort_index().dropna(subset=["Open", "High", "Low", "Close"])


def cluster_levels(values, tolerance):
    clusters = []
    for value, stamp in values:
        match = next((c for c in clusters if abs(value - c["level"]) / c["level"] <= tolerance), None)
        if match is None:
            clusters.append({"level": float(value), "hits": 1, "last_touch": stamp})
        else:
            match["level"] = (match["level"] * match["hits"] + float(value)) / (match["hits"] + 1)
            match["hits"] += 1
            match["last_touch"] = max(match["last_touch"], stamp)
    return clusters


def analyse_breakouts(frame, avg_daily_value, min_touches, proximity_pct):
    if frame is None or frame.empty:
        return []
    bars = clean_frame(frame)
    # Yahoo may include the currently forming 15-minute candle; discard it.
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    if len(bars) and (now - bars.index[-1]) < pd.Timedelta(minutes=15):
        bars = bars.iloc[:-1]
    if len(bars) < 35:
        return []

    highs, lows = bars["High"].astype(float), bars["Low"].astype(float)
    piv_hi, piv_lo = [], []
    # Three candles on each side define a swing point; require separated retests.
    for i in range(3, len(bars) - 3):
        stamp = bars.index[i]
        if highs.iloc[i] >= highs.iloc[i-3:i+4].max():
            piv_hi.append((float(highs.iloc[i]), stamp))
        if lows.iloc[i] <= lows.iloc[i-3:i+4].min():
            piv_lo.append((float(lows.iloc[i]), stamp))

    # Strong levels: at least two distinct swing reactions within 0.30%.
    resistance_levels = [x for x in cluster_levels(piv_hi, 0.003) if x["hits"] >= min_touches]
    support_levels = [x for x in cluster_levels(piv_lo, 0.003) if x["hits"] >= 2]
    if not resistance_levels and not support_levels:
        return []

    prev, cur = bars.iloc[-2], bars.iloc[-1]
    close, high, low = float(cur["Close"]), float(cur["High"]), float(cur["Low"])
    volume = float(cur.get("Volume", 0) or 0)
    vol_avg = float(bars["Volume"].tail(21).iloc[:-1].mean()) if "Volume" in bars and len(bars) >= 22 else 0
    vol_ratio = volume / vol_avg if vol_avg > 0 else 0
    signals = []

    for side, levels in (("BUY", resistance_levels), ("SELL", support_levels)):
        for level in levels:
            price = level["level"]
            distance = (price - close) / price if side == "BUY" else (close - price) / price
            crossed = close > price * 1.001 if side == "BUY" else close < price * 0.999
            near = 0 <= distance <= (proximity_pct / 100)
            if not crossed and not near:
                continue
            state = "BREAKOUT" if crossed and vol_ratio >= 1.5 else ("VOLUME WAIT" if crossed else "READY")
            if crossed and vol_ratio < 1.5:
                # A close through the level without volume is not a confirmed breakout.
                state = "VOLUME WAIT"
            if state == "READY" and vol_ratio < 0.8:
                continue
            entry = close
            sl = min(float(cur["Low"]), price * 0.997) if side == "BUY" else max(float(cur["High"]), price * 1.003)
            risk = abs(entry - sl)
            target = entry + 2 * risk if side == "BUY" else entry - 2 * risk
            signals.append({
                "Direction": side, "Status": state, "Level": round(price, 2),
                "Level touches": level["hits"], "Last touch": level["last_touch"].strftime("%d-%b"),
                "LTP": round(close, 2), "Distance to level %": round(abs(distance) * 100, 2),
                "15m volume vs avg": f"{vol_ratio:.1f}x", "Entry reference": round(entry, 2),
                "Stop-loss reference": round(sl, 2), "Target (1:2)": round(target, 2),
                "20D avg traded value ₹Cr": round(avg_daily_value / 1e7, 1),
            })
    # Keep the nearest strong level per direction and stock.
    best = {}
    for signal in signals:
        key = signal["Direction"]
        if key not in best or signal["Distance to level %"] < best[key]["Distance to level %"]:
            best[key] = signal
    return list(best.values())


st.title("📈 TradeMind India | 15-Minute Breakout Watchlist")
st.caption("Nifty 500 · High-liquidity stocks · Strong multi-touch support/resistance · Completed 15-minute candles")

with st.sidebar:
    st.header("Scanner settings")
    top_n = st.slider("Highest-liquidity stocks to scan", 25, 200, 100, 25)
    min_value = st.number_input("Minimum 20-day average traded value (₹ crore)", 0.0, 10000.0, 10.0, 1.0)
    min_touches = st.selectbox("Strong level minimum touches", [2, 3], index=0)
    proximity = st.select_slider("Ready zone from level", options=[0.3, 0.5, 0.6, 1.0], value=0.6, format_func=lambda x: f"{x:.1f}%")
    refresh = st.button("Refresh scanner", use_container_width=True)
    st.caption("Breakout confirmation requires a completed 15-minute close beyond the level and volume at least 1.5× its recent average.")

if refresh:
    load_universe.clear()
    download_daily.clear()
    download_15m.clear()
    st.rerun()

try:
    with st.spinner("Ranking Nifty 500 stocks by traded value…"):
        universe = load_universe()
        daily = download_daily(tuple(universe["Ticker"]))
        liquid_rows = []
        for symbol, company, ticker in universe.itertuples(index=False, name=None):
            frame = daily.get(ticker)
            if frame is None or frame.empty or "Volume" not in frame:
                continue
            d = clean_frame(frame).tail(20)
            avg_value = float((d["Close"].astype(float) * d["Volume"].astype(float)).mean())
            if avg_value >= min_value * 1e7:
                liquid_rows.append({"Symbol": symbol, "Company": company, "Ticker": ticker, "AvgValue": avg_value})
        liquid = pd.DataFrame(liquid_rows)
        if liquid.empty:
            st.warning("No stocks passed the liquidity filter. Lower the minimum traded-value setting.")
            st.stop()
        liquid = liquid.sort_values("AvgValue", ascending=False).head(top_n)
    with st.spinner(f"Checking completed 15-minute candles for {len(liquid)} liquid stocks…"):
        intraday = download_15m(tuple(liquid["Ticker"]))
    buy_rows, sell_rows = [], []
    for row in liquid.itertuples(index=False):
        signals = analyse_breakouts(intraday.get(row.Ticker), row.AvgValue, min_touches, proximity)
        for signal in signals:
            signal["Stock"] = row.Symbol
            signal["Company"] = row.Company
            (buy_rows if signal["Direction"] == "BUY" else sell_rows).append(signal)
except Exception as error:
    st.error(f"Scanner could not complete: {error}")
    st.info("Yahoo Finance is an unofficial data feed and may delay, omit or rate-limit intraday candles. Check prices with your broker.")
    st.stop()

buy_df, sell_df = pd.DataFrame(buy_rows), pd.DataFrame(sell_rows)
if not buy_df.empty:
    buy_df = buy_df.sort_values(["Status", "Distance to level %"], ascending=[True, True])
if not sell_df.empty:
    sell_df = sell_df.sort_values(["Status", "Distance to level %"], ascending=[True, True])

m1, m2, m3 = st.columns(3)
m1.metric("Liquid stocks scanned", len(liquid))
m2.metric("BUY watchlist", len(buy_df))
m3.metric("SELL watchlist", len(sell_df))

left, right = st.columns(2)
with left:
    st.subheader("🟢 BUY — Resistance breakout")
    st.caption("READY = close below strong resistance and within the selected ready zone. BREAKOUT = 15m close above resistance with 1.5× volume.")
    if buy_df.empty:
        st.info("No BUY candidates near strong resistance right now.")
    else:
        st.dataframe(buy_df, use_container_width=True, hide_index=True)
with right:
    st.subheader("🔴 SELL — Support breakdown")
    st.caption("READY = close above strong support and within the selected ready zone. BREAKOUT = 15m close below support with 1.5× volume.")
    if sell_df.empty:
        st.info("No SELL candidates near strong support right now.")
    else:
        st.dataframe(sell_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("How this scanner defines strong levels")
st.markdown("""
- **Universe:** Nifty 500, ranked by 20-day average traded value; default top 100 and minimum ₹10 crore.
- **Strong resistance/support:** At least the selected number of swing-high or swing-low reactions clustered within 0.30%.
- **READY:** Latest completed 15-minute close is within the selected distance below resistance (BUY) or above support (SELL).
- **BREAKOUT:** A completed 15-minute candle closes at least 0.10% beyond the level and volume is at least 1.5× the average of the prior 20 candles.
- **VOLUME WAIT:** Price closed beyond the level, but volume did not confirm. It is not labelled a confirmed breakout.
- Entry, stop and 1:2 target are reference levels only; they are not automatic orders or a guarantee of follow-through.
""")
st.warning("Data note: Yahoo Finance intraday data is unofficial and can be delayed, incomplete or unavailable. This scanner refreshes data periodically but is not guaranteed real-time. Verify the 15-minute candle and volume with your broker before acting.")
st.caption("Screening tool only. No broker orders are placed. Breakouts can fail.")
