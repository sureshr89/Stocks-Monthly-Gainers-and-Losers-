from __future__ import annotations

from io import StringIO
import os
import time

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India | Nifty 500 Gainers & Losers", page_icon="📈", layout="wide")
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


@st.cache_data(ttl=300, show_spinner=False)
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
        time.sleep(0.1)
    return result


st.title("📈 TradeMind India | Nifty 500 Gainers & Losers")
st.caption("Top daily gainers and losers, ranked by traded-value liquidity. No swing levels or trading signals.")

with st.sidebar:
    st.header("Scanner settings")
    min_value = st.number_input("Minimum 20-day average traded value (₹ crore)", min_value=0.0, max_value=10000.0, value=10.0, step=1.0)
    show_n = st.selectbox("Stocks to show in each list", [10, 20, 30, 50, 100, 500], index=3)
    refresh = st.button("Refresh data", use_container_width=True)
    st.caption("Liquidity ranking uses average daily traded value (Close × Volume) over the latest 20 available sessions.")

if refresh:
    load_universe.clear()
    download_daily.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 stocks and calculating daily performance and liquidity…"):
        universe = load_universe()
        daily = download_daily(tuple(universe["Ticker"]))
        records = []
        for stock, company, ticker in universe.itertuples(index=False, name=None):
            frame = daily.get(ticker)
            if frame is None or frame.empty:
                continue
            frame = frame.copy().dropna(subset=["Close", "Volume"])
            if len(frame) < 2:
                continue
            # Use the latest available daily bar and its previous session close.
            latest = frame.iloc[-1]
            previous = frame.iloc[-2]
            close = float(latest["Close"])
            prev_close = float(previous["Close"])
            volume = float(latest["Volume"])
            if close <= 0 or prev_close <= 0:
                continue
            avg_value = float((frame.tail(20)["Close"].astype(float) * frame.tail(20)["Volume"].astype(float)).mean())
            if avg_value < min_value * 1e7:
                continue
            change_pct = (close / prev_close - 1) * 100
            records.append({
                "Stock": stock,
                "Company": company,
                "LTP / Latest close": round(close, 2),
                "Change %": round(change_pct, 2),
                "Traded value today ₹Cr": round(close * volume / 1e7, 2),
                "20D avg traded value ₹Cr": round(avg_value / 1e7, 2),
            })

    market = pd.DataFrame(records)
    if market.empty:
        st.warning("No Nifty 500 stocks passed the data and liquidity filters. Try lowering the minimum traded value or refresh later.")
        st.stop()

    gainers = market[market["Change %"] > 0].sort_values(
        ["20D avg traded value ₹Cr", "Change %"], ascending=[False, False]
    ).head(show_n).reset_index(drop=True)
    losers = market[market["Change %"] < 0].sort_values(
        ["20D avg traded value ₹Cr", "Change %"], ascending=[False, True]
    ).head(show_n).reset_index(drop=True)

    a, b, c = st.columns(3)
    a.metric("Nifty 500 stocks with data", len(market))
    b.metric("Gainers", int((market["Change %"] > 0).sum()))
    c.metric("Losers", int((market["Change %"] < 0).sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("🟢 TOP GAINERS")
        st.caption("Filtered by liquidity, highest 20-day average traded value first.")
        st.dataframe(gainers, use_container_width=True, hide_index=True)
    with right:
        st.subheader("🔴 TOP LOSERS")
        st.caption("Filtered by liquidity, highest 20-day average traded value first.")
        st.dataframe(losers, use_container_width=True, hide_index=True)

    st.caption(f"Last data date: {pd.Timestamp(daily[next(iter(daily))].index[-1]).date() if daily else 'Unavailable'} · Lists refresh from Yahoo Finance data every 5 minutes.")
except Exception as error:
    st.error(f"Unable to load the Nifty 500 lists: {error}")
    st.info("The constituent list or Yahoo Finance data may be temporarily unavailable. Use Refresh data and try again.")

st.warning("Data note: Yahoo Finance is an unofficial market-data source. Prices and volumes may be delayed, incomplete, or unavailable. Verify market data with your broker before making decisions.")
st.caption("This page displays daily market performance and liquidity only. It does not generate BUY/SELL signals or place orders.")
