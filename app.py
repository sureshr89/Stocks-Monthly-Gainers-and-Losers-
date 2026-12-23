from __future__ import annotations

from io import StringIO
import os
import time

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India | Nifty 500 Monthly Gainers & Losers", page_icon="📈", layout="wide")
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
        # Three months of history ensures we have a trading-day close from at least one calendar month ago.
        data = yf.download(batch, period="3mo", interval="1d", group_by="ticker",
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


st.title("📈 TradeMind India | Nifty 500 Monthly Gainers & Losers")
st.caption("Monthly performance is calculated from the latest close versus the last available trading-day close on or before one calendar month earlier. Lists are ranked by monthly percentage change.")

with st.sidebar:
    st.header("Scanner settings")
    min_value = st.number_input("Minimum 20-day average traded value (₹ crore)", min_value=0.0, max_value=10000.0, value=10.0, step=1.0)
    show_n = st.selectbox("Stocks to show in each list", [10, 20, 30, 50, 100, 500], index=3)
    refresh = st.button("Refresh data", use_container_width=True)
    st.caption("Liquidity filter uses average daily traded value (Close × Volume) over the latest 20 available sessions.")

if refresh:
    load_universe.clear()
    download_daily.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 stocks and calculating monthly performance and liquidity…"):
        universe = load_universe()
        daily = download_daily(tuple(universe["Ticker"]))
        records = []
        for stock, company, ticker in universe.itertuples(index=False, name=None):
            frame = daily.get(ticker)
            if frame is None or frame.empty:
                continue
            frame = frame.copy().dropna(subset=["Close", "Volume"]).sort_index()
            if len(frame) < 2:
                continue

            latest = frame.iloc[-1]
            latest_date = pd.Timestamp(frame.index[-1])
            reference_cutoff = latest_date - pd.DateOffset(months=1)
            reference_rows = frame.loc[frame.index <= reference_cutoff]
            if reference_rows.empty:
                continue

            reference = reference_rows.iloc[-1]
            close = float(latest["Close"])
            reference_close = float(reference["Close"])
            volume = float(latest["Volume"])
            if close <= 0 or reference_close <= 0:
                continue

            recent = frame.tail(20)
            avg_value = float((recent["Close"].astype(float) * recent["Volume"].astype(float)).mean())
            if avg_value < min_value * 1e7:
                continue

            monthly_change_pct = (close / reference_close - 1) * 100
            records.append({
                "Stock": stock,
                "Company": company,
                "Latest close ₹": round(close, 2),
                "1M reference date": pd.Timestamp(reference.name).date().isoformat(),
                "1M reference close ₹": round(reference_close, 2),
                "1M change %": round(monthly_change_pct, 2),
                "Traded value today ₹Cr": round(close * volume / 1e7, 2),
                "20D avg traded value ₹Cr": round(avg_value / 1e7, 2),
            })

    market = pd.DataFrame(records)
    if market.empty:
        st.warning("No Nifty 500 stocks passed the data and liquidity filters. Try lowering the minimum traded value or refresh later.")
        st.stop()

    gainers = market[market["1M change %"] > 0].sort_values(
        ["1M change %", "20D avg traded value ₹Cr"], ascending=[False, False]
    ).head(show_n).reset_index(drop=True)
    losers = market[market["1M change %"] < 0].sort_values(
        ["1M change %", "20D avg traded value ₹Cr"], ascending=[True, False]
    ).head(show_n).reset_index(drop=True)

    a, b, c = st.columns(3)
    a.metric("Nifty 500 stocks with data", len(market))
    b.metric("Monthly gainers", int((market["1M change %"] > 0).sum()))
    c.metric("Monthly losers", int((market["1M change %"] < 0).sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("🟢 TOP MONTHLY GAINERS")
        st.caption("Highest 1-month percentage gains first; liquidity breaks ties.")
        st.dataframe(gainers, use_container_width=True, hide_index=True)
    with right:
        st.subheader("🔴 TOP MONTHLY LOSERS")
        st.caption("Largest 1-month percentage losses first; liquidity breaks ties.")
        st.dataframe(losers, use_container_width=True, hide_index=True)

    latest_dates = [pd.Timestamp(frame.index[-1]).date().isoformat() for frame in daily.values() if frame is not None and not frame.empty]
    last_data_date = max(latest_dates) if latest_dates else "Unavailable"
    st.caption(f"Last data date: {last_data_date} · Yahoo Finance data refreshes every 5 minutes.")

except Exception as error:
    st.error(f"Unable to load the Nifty 500 lists: {error}")
    st.info("The constituent list or Yahoo Finance data may be temporarily unavailable. Use Refresh data and try again.")

st.warning("Data note: Yahoo Finance is an unofficial market-data source. Prices and volumes may be delayed, incomplete, or unavailable. Verify market data with your broker before making decisions.")
st.caption("This page displays monthly market performance and liquidity only. It does not generate BUY/SELL signals or place orders.")
