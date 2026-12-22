from __future__ import annotations

from io import StringIO
import os
import time

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India | Daily Candle Level Matches", page_icon="📈", layout="wide")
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
        "Stock": source[symbol_col].astype(str).str.strip().str.upper(),
        "Company": source[name_col].astype(str).str.strip() if name_col else source[symbol_col].astype(str),
    })
    result = result[result["Stock"].str.fullmatch(r"[A-Z0-9&-]+", na=False)].drop_duplicates("Stock")
    result["Ticker"] = result["Stock"] + ".NS"
    return result.reset_index(drop=True)


@st.cache_data(ttl=900, show_spinner=False)
def download_daily(tickers):
    result = {}
    for start in range(0, len(tickers), 50):
        batch = list(tickers[start:start + 50])
        data = yf.download(batch, period="6mo", interval="1d", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=25)
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            for ticker in batch:
                if ticker in data.columns.get_level_values(0):
                    result[ticker] = data[ticker].dropna(how="all")
        elif len(batch) == 1:
            result[batch[0]] = data.dropna(how="all")
        time.sleep(0.1)
    return result


def clean_daily(frame):
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
    return frame.sort_index().dropna(subset=["High", "Low", "Close"])


def find_daily_matches(frame, tolerance_pct, min_age_days, max_touches):
    if frame is None or frame.empty:
        return [], []
    data = clean_daily(frame)
    if len(data) < 12:
        return [], []
    # Yahoo's last daily row may be today's unfinished session. Use yesterday's completed session.
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    if data.index[-1].date() >= today:
        data = data.iloc[:-1]
    if len(data) < 10:
        return [], []
    yesterday = data.iloc[-1]
    ydate = pd.Timestamp(data.index[-1])
    older = data.iloc[:-1]
    tolerance = tolerance_pct / 100.0
    buy, sell = [], []

    for side, yesterday_price, column in (
        ("BUY", float(yesterday["Low"]), "Low"),
        ("SELL", float(yesterday["High"]), "High"),
    ):
        candidates = []
        for i in range(len(older)):
            old_date = pd.Timestamp(older.index[i])
            age = (ydate.date() - old_date.date()).days
            if age < min_age_days:
                continue
            level = float(older.iloc[i][column])
            if level <= 0 or abs(yesterday_price - level) / level > tolerance:
                continue
            # Count later daily candles whose same-side extreme revisited this level.
            later = data.iloc[i + 1:]
            touches = int(((later[column].astype(float) - level).abs() / level <= tolerance).sum())
            if touches <= max_touches:
                candidates.append({
                    "Level date": old_date.strftime("%d-%b-%Y"),
                    "Level age (days)": age,
                    "Old daily " + column.lower(): round(level, 2),
                    "Yesterday " + column.lower(): round(yesterday_price, 2),
                    "Touches since level": touches,
                    "LTP (latest close)": round(float(data["Close"].iloc[-1]), 2),
                    "Match distance %": round(abs(yesterday_price - level) / level * 100, 3),
                })
        candidates.sort(key=lambda x: (x["Touches since level"], x["Match distance %"], -x["Level age (days)"]))
        if candidates:
            (buy if side == "BUY" else sell).append(candidates[0])
    return buy, sell


st.title("📊 TradeMind India | Daily Candle Support & Resistance Matches")
st.caption("Nifty 500 · Yesterday's daily low matched to older daily lows (BUY) · Yesterday's daily high matched to older daily highs (SELL)")

with st.sidebar:
    st.header("Match settings")
    top_n = st.slider("Highest-liquidity stocks to scan", 25, 200, 100, 25)
    min_value = st.number_input("Minimum 20-day average traded value (₹ crore)", 0.0, 10000.0, 10.0, 1.0)
    tolerance = st.select_slider("Daily high/low matching tolerance", options=[0.1, 0.2, 0.3, 0.5], value=0.2, format_func=lambda x: f"{x:.1f}%")
    min_age = st.selectbox("Minimum age of old candle level", [7, 10, 14, 21], index=0, format_func=lambda x: f"{x} calendar days")
    max_touches = st.selectbox("Maximum touches since old level formed", [0, 1, 2], index=2)
    refresh = st.button("Refresh list", use_container_width=True)
    st.caption("Touch count includes yesterday's matching candle. Levels with more touches are excluded.")

if refresh:
    load_universe.clear()
    download_daily.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 and ranking by traded value…"):
        universe = load_universe()
        daily_data = download_daily(tuple(universe["Ticker"]))
        ranked = []
        for stock, company, ticker in universe.itertuples(index=False, name=None):
            frame = daily_data.get(ticker)
            if frame is None or frame.empty or "Volume" not in frame:
                continue
            d = clean_daily(frame).tail(20)
            avg_value = float((d["Close"].astype(float) * d["Volume"].astype(float)).mean())
            if avg_value >= min_value * 1e7:
                ranked.append({"Stock": stock, "Company": company, "Ticker": ticker, "Avg traded value ₹Cr": avg_value / 1e7})
        liquid = pd.DataFrame(ranked)
        if liquid.empty:
            st.warning("No stocks passed the liquidity filter. Lower the minimum traded-value setting.")
            st.stop()
        liquid = liquid.sort_values("Avg traded value ₹Cr", ascending=False).head(top_n)
    buy_rows, sell_rows = [], []
    with st.spinner(f"Matching yesterday's daily candles against older levels in {len(liquid)} liquid stocks…"):
        for row in liquid.itertuples(index=False):
            buy, sell = find_daily_matches(daily_data.get(row.Ticker), tolerance, min_age, max_touches)
            for side_rows, found in ((buy_rows, buy), (sell_rows, sell)):
                for match in found:
                    side_rows.append({"Stock": row.Stock, "Company": row.Company, **match,
                                      "20D avg traded value ₹Cr": round(row[3], 1)})
except Exception as error:
    st.error(f"Unable to build the daily candle match list: {error}")
    st.info("Yahoo Finance is an unofficial data feed. Verify daily OHLC and LTP with your broker.")
    st.stop()

buy_df, sell_df = pd.DataFrame(buy_rows), pd.DataFrame(sell_rows)
if not buy_df.empty:
    buy_df = buy_df.sort_values(["Touches since level", "Match distance %", "Stock"])
if not sell_df.empty:
    sell_df = sell_df.sort_values(["Touches since level", "Match distance %", "Stock"])

a, b, c = st.columns(3)
a.metric("Liquid stocks scanned", len(liquid))
b.metric("BUY daily-low matches", len(buy_df))
c.metric("SELL daily-high matches", len(sell_df))
left, right = st.columns(2)
with left:
    st.subheader("🟢 BUY — Yesterday's low matches old daily low")
    if buy_df.empty:
        st.info("No qualifying daily-low matches found.")
    else:
        st.dataframe(buy_df, use_container_width=True, hide_index=True)
with right:
    st.subheader("🔴 SELL — Yesterday's high matches old daily high")
    if sell_df.empty:
        st.info("No qualifying daily-high matches found.")
    else:
        st.dataframe(sell_df, use_container_width=True, hide_index=True)

st.divider()
st.markdown(f"""
**Matching rules**
- Nifty 500, ranked by 20-day average traded value; default top 100 and minimum ₹10 crore.
- BUY compares yesterday's **daily low** only with older daily **lows**.
- SELL compares yesterday's **daily high** only with older daily **highs**.
- Older candle must be at least **{min_age} calendar days** old.
- Matching tolerance: **{tolerance:.1f}%**.
- Maximum revisits after the old candle formed: **{max_touches}** (includes yesterday's candle).
- No swing/pivot detection and no intraday candle calculations.
""")
st.warning("The lists are historical price-level matches, not trade recommendations. Yahoo Finance daily data can be delayed or incomplete; confirm prices with your broker.")
st.caption("No orders are placed. A matched level may break rather than hold.")
