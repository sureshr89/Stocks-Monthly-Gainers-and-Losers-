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


@st.cache_data(ttl=300, show_spinner=False)
def download_prices(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV in batches and return one frame per Yahoo ticker."""
    all_prices: dict[str, pd.DataFrame] = {}
    for offset in range(0, len(tickers), BATCH_SIZE):
        batch = list(tickers[offset : offset + BATCH_SIZE])
        downloaded = yf.download(
            tickers=batch, period="3mo", interval="1d", group_by="ticker",
            auto_adjust=False, actions=False, progress=False, threads=True, timeout=30,
        )
        if downloaded is None or downloaded.empty:
            continue
        if isinstance(downloaded.columns, pd.MultiIndex):
            top_level = set(downloaded.columns.get_level_values(0))
            for ticker in batch:
                if ticker in top_level:
                    frame = downloaded[ticker].copy().dropna(how="all")
                    if not frame.empty:
                        all_prices[ticker] = frame
        elif len(batch) == 1:
            frame = downloaded.copy().dropna(how="all")
            if not frame.empty:
                all_prices[batch[0]] = frame
        time.sleep(0.2)
    return all_prices


@st.cache_data(ttl=50, show_spinner=False)
def download_intraday(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Fetch one-minute bars; Yahoo only exposes a short recent intraday history."""
    live_prices: dict[str, pd.DataFrame] = {}
    for offset in range(0, len(tickers), BATCH_SIZE):
        batch = list(tickers[offset : offset + BATCH_SIZE])
        downloaded = yf.download(
            tickers=batch, period="1d", interval="1m", group_by="ticker",
            auto_adjust=False, actions=False, progress=False, threads=True, timeout=30,
            prepost=False,
        )
        if downloaded is None or downloaded.empty:
            continue
        if isinstance(downloaded.columns, pd.MultiIndex):
            top_level = set(downloaded.columns.get_level_values(0))
            for ticker in batch:
                if ticker in top_level:
                    frame = downloaded[ticker].copy().dropna(how="all")
                    if not frame.empty:
                        live_prices[ticker] = frame
        elif len(batch) == 1:
            frame = downloaded.copy().dropna(how="all")
            if not frame.empty:
                live_prices[batch[0]] = frame
        time.sleep(0.2)
    return live_prices


INDEX_TICKERS = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK NIFTY": "^NSEBANK",
    "INDIA VIX": "^INDIAVIX",
}
@st.cache_data(ttl=300, show_spinner=False)
def download_index_daily() -> dict[str, pd.DataFrame]:
    """Daily index bars provide the previous completed session close."""
    tickers = list(INDEX_TICKERS.values())
    downloaded = yf.download(
        tickers=tickers, period="5d", interval="1d", group_by="ticker",
        auto_adjust=False, actions=False, progress=False, threads=True, timeout=25,
    )
    result: dict[str, pd.DataFrame] = {}
    if downloaded is None or downloaded.empty or not isinstance(downloaded.columns, pd.MultiIndex):
        return result
    top_level = set(downloaded.columns.get_level_values(0))
    for label, ticker in INDEX_TICKERS.items():
        if ticker in top_level:
            frame = downloaded[ticker].copy().dropna(how="all")
            if not frame.empty:
                result[label] = frame
    return result


@st.cache_data(ttl=50, show_spinner=False)
def download_index_intraday() -> dict[str, pd.DataFrame]:
    """Fetch one-minute index bars for Nifty 50 and Nifty 100."""
    tickers = list(INDEX_TICKERS.values())
    downloaded = yf.download(
        tickers=tickers, period="1d", interval="1m", group_by="ticker",
        auto_adjust=False, actions=False, progress=False, threads=True, timeout=25,
        prepost=False,
    )
    result: dict[str, pd.DataFrame] = {}
    if downloaded is None or downloaded.empty or not isinstance(downloaded.columns, pd.MultiIndex):
        return result
    top_level = set(downloaded.columns.get_level_values(0))
    for label, ticker in INDEX_TICKERS.items():
        if ticker in top_level:
            frame = downloaded[ticker].copy().dropna(how="all")
            if not frame.empty:
                result[label] = frame
    return result


def build_index_snapshot(
    daily_data: dict[str, pd.DataFrame],
    intraday_data: dict[str, pd.DataFrame],
    live: bool,
) -> dict[str, dict[str, float | str]]:
    """Combine latest index minute bar with the previous completed daily close."""
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    snapshot: dict[str, dict[str, float | str]] = {}
    for label in INDEX_TICKERS:
        daily = daily_data.get(label)
        if daily is None or daily.empty:
            continue
        daily = daily.copy()
        daily.index = pd.to_datetime(daily.index)
        if getattr(daily.index, "tz", None) is not None:
            daily.index = daily.index.tz_convert("Asia/Kolkata").tz_localize(None)
        daily = daily.sort_index().dropna(subset=["Close"])
        if daily.empty:
            continue
        # After the NSE cash-market closing process, today's daily bar may be
        # used as the completed session for next-day preparation. Before 16:00
        # IST, always exclude today's potentially incomplete daily candle.
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
        allow_today = now_ist.weekday() < 5 and now_ist.time() >= pd.Timestamp("16:00").time()
        completed = daily.loc[(daily.index.date <= today) if allow_today else (daily.index.date < today)]
        if completed.empty:
            continue
        previous_close = float(completed.iloc[-1]["Close"])
        ltp = float(completed.iloc[-1]["Close"])
        open_price = float(completed.iloc[-1]["Open"]) if pd.notna(completed.iloc[-1]["Open"]) else ltp
        latest_time = str(pd.Timestamp(completed.index[-1]))
        if live:
            minute = intraday_data.get(label)
            if minute is not None and not minute.empty:
                minute = minute.copy()
                minute.index = pd.to_datetime(minute.index)
                if getattr(minute.index, "tz", None) is not None:
                    minute.index = minute.index.tz_convert("Asia/Kolkata").tz_localize(None)
                minute = minute.sort_index()
                session = minute.loc[minute.index.date == today].dropna(subset=["Close"])
                if not session.empty:
                    ltp = float(session.iloc[-1]["Close"])
                    first_open = session.iloc[0].get("Open")
                    if pd.notna(first_open) and float(first_open) > 0:
                        open_price = float(first_open)
                    latest_time = str(pd.Timestamp(session.index[-1]))
        change = ltp - previous_close
        change_pct = change / previous_close * 100 if previous_close else 0.0
        snapshot[label] = {
            "LTP": ltp, "Open": open_price, "Previous Close": previous_close,
            "Change": change, "Change %": change_pct, "Latest Bar": latest_time,
        }
    return snapshot


@st.cache_data(ttl=300, show_spinner=False)
def download_index_history() -> dict[str, pd.DataFrame]:
    """Daily history for index support/resistance calculations."""
    result = {}
    for label, ticker in INDEX_TICKERS.items():
        try:
            frame = yf.download(ticker, period="3mo", interval="1d", auto_adjust=False, progress=False, threads=False)
            if frame is not None and not frame.empty:
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(0)
                result[label] = frame.dropna(how="all")
        except Exception:
            continue
    return result


def build_index_analysis(daily_data, intraday_data):
    """Index snapshot and previous-session pivot support/resistance levels."""
    rows = []
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now.date()
    for label in INDEX_TICKERS:
        daily = daily_data.get(label)
        if daily is None or daily.empty:
            continue
        frame = daily.copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
        frame = frame.sort_index().dropna(subset=["High", "Low", "Close"])
        completed = frame.loc[frame.index.date < today]
        if completed.empty:
            completed = frame
        prev = completed.iloc[-1]
        close, high, low = float(prev["Close"]), float(prev["High"]), float(prev["Low"])
        pivot = (high + low + close) / 3
        r1, s1 = 2 * pivot - low, 2 * pivot - high
        r2, s2 = pivot + (high - low), pivot - (high - low)
        ltp = close
        latest_time = pd.Timestamp(completed.index[-1])
        minute = intraday_data.get(label)
        if minute is not None and not minute.empty:
            minute = minute.copy()
            minute.index = pd.to_datetime(minute.index)
            if getattr(minute.index, "tz", None) is not None:
                minute.index = minute.index.tz_convert("Asia/Kolkata").tz_localize(None)
            session = minute.loc[minute.index.date == today].dropna(subset=["Close"])
            if not session.empty:
                ltp = float(session.iloc[-1]["Close"])
                latest_time = pd.Timestamp(session.index[-1])
        age = max(0, (now.tz_localize(None) - latest_time).total_seconds() / 60)
        bias = "Volatility gauge" if label == "INDIA VIX" else ("Bullish vs pivot" if ltp > pivot else ("Bearish vs pivot" if ltp < pivot else "At pivot"))
        rows.append({"Index": label, "LTP": round(ltp, 2), "Previous Close": round(close, 2),
            "Change %": round((ltp / close - 1) * 100, 2) if close else 0, "Pivot": round(pivot, 2),
            "Support 1": round(s1, 2), "Support 2": round(s2, 2), "Resistance 1": round(r1, 2),
            "Resistance 2": round(r2, 2), "Bias": bias,
            "Data Time (IST)": latest_time.strftime("%d-%b-%Y %H:%M:%S"), "Age (min)": round(age, 1)})
    return pd.DataFrame(rows)

def build_metrics(
    universe: pd.DataFrame,
    price_data: dict[str, pd.DataFrame],
    intraday_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build monthly performance and liquidity metrics for every usable constituent."""
    today_ist = pd.Timestamp.now(tz="Asia/Kolkata").date()
    first_day_this_month = pd.Timestamp(date(today_ist.year, today_ist.month, 1))
    rows: list[dict] = []

    for symbol, company, ticker in universe.itertuples(index=False, name=None):
        frame = price_data.get(ticker)
        if frame is None or frame.empty:
            continue
        frame = frame.copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_localize(None)
        frame = frame.sort_index()
        if not {"Open", "High", "Low", "Close", "Volume"}.issubset(frame.columns):
            continue
        valid = frame.dropna(subset=["Open", "Close", "Volume"])
        if valid.empty:
            continue

        # Freeze all monthly-performance and liquidity calculations at the last
        # completed trading session. Today's partial daily candle must not enter
        # the planned gainers/losers list or its liquidity filters.
        # Use today's daily candle only after the NSE closing process has
        # completed. Before 16:00 IST, keep the previous completed session.
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
        allow_today = now_ist.weekday() < 5 and now_ist.time() >= pd.Timestamp("16:00").time()
        completed = valid.loc[
            (valid.index.date <= today_ist) if allow_today else (valid.index.date < today_ist)
        ]
        if completed.empty:
            continue
        latest = completed.iloc[-1]
        latest_date = pd.Timestamp(completed.index[-1]).date()
        previous_month = completed.loc[completed.index < first_day_this_month]
        if previous_month.empty:
            continue
        previous_close = float(previous_month.iloc[-1]["Close"])
        open_price = float(latest["Open"])
        if previous_close <= 0 or open_price <= 0:
            continue

        # Monthly return and liquidity metrics use completed daily data only.
        # Intraday bars update LTP and today's Open only.
        ltp = float(latest["Close"])
        # Outside market hours, retain the latest completed session's volume.
        # During market hours, replace it with the sum of today's available 1m volume.
        volume = float(latest["Volume"])
        live_frame = intraday_data.get(ticker)
        if live_frame is not None and not live_frame.empty:
            live_frame = live_frame.copy()
            live_frame.index = pd.to_datetime(live_frame.index)
            if getattr(live_frame.index, "tz", None) is not None:
                live_frame.index = live_frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
            live_frame = live_frame.sort_index()
            session_bars = live_frame.loc[live_frame.index.date == today_ist]
            usable_minutes = session_bars.dropna(subset=["Close"])
            if not usable_minutes.empty:
                ltp = float(usable_minutes.iloc[-1]["Close"])
                first_minute = usable_minutes.iloc[0]
                if pd.notna(first_minute.get("Open")) and float(first_minute["Open"]) > 0:
                    open_price = float(first_minute["Open"])
                if "Volume" in usable_minutes.columns:
                    volume = float(usable_minutes["Volume"].fillna(0).sum())

        current_value = ltp * volume

        # Monthly ranking is deliberately fixed to the previous completed close.
        monthly_change = float(latest["Close"]) - previous_close
        monthly_pct = monthly_change / previous_close * 100.0
        day_pct = (ltp - open_price) / open_price * 100.0
        session_change_pct = (ltp / float(latest["Close"]) - 1) * 100.0 if float(latest["Close"]) > 0 else 0.0
        last_20 = completed.tail(20)
        avg_value = float((last_20["Close"].astype(float) * last_20["Volume"].astype(float)).mean())
        avg_volume = float(last_20["Volume"].astype(float).mean())
        # Compare current-session volume with the time-proportional expectation,
        # rather than a full day's average (which understates early-session activity).
        if avg_volume > 0 and market_open:
            elapsed_minutes = max(1.0, min(375.0, (now_ist.hour * 60 + now_ist.minute) - (9 * 60 + 15)))
            expected_volume = avg_volume * elapsed_minutes / 375.0
            relative_volume = volume / expected_volume if expected_volume > 0 else float("nan")
        else:
            relative_volume = volume / avg_volume if avg_volume > 0 else float("nan")

        rows.append({
            "Company": company, "Symbol": symbol, "LTP": ltp, "Open": open_price,
            "Previous Month Close": previous_close,
            "PDH": float(latest["High"]), "PDL": float(latest["Low"]),
            "Monthly Change ₹": monthly_change, "Monthly Change %": monthly_pct,
            "LTP vs Open ₹": ltp - open_price, "LTP vs Open %": day_pct,
            "Day Change %": day_pct, "Session Change vs Previous Close %": session_change_pct,
            "Today's Volume": int(volume),
            "20D Avg Volume": int(avg_volume), "Today's Traded Value ₹": current_value,
            "20D Avg Traded Value ₹": avg_value, "Relative Volume": relative_volume,
            "Latest Data Date": latest_date.isoformat(), "Yahoo Ticker": ticker,
        })
    metrics = pd.DataFrame(rows)
    if not metrics.empty:
        metrics["Liquidity Rank"] = metrics["20D Avg Traded Value ₹"].rank(method="min", ascending=False).astype(int)
        metrics["Today's Activity Rank"] = metrics["Today's Traded Value ₹"].rank(method="min", ascending=False).astype(int)
    return metrics



def render_table(title: str, frame: pd.DataFrame, key: str) -> None:
    st.subheader(title)
    if frame.empty:
        st.info("No stocks match these filters right now.")
        return
    display = frame.drop(columns=["Yahoo Ticker"], errors="ignore").copy()
    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=min(720, 120 + 38 * len(display)),
        column_config={
            "LTP": st.column_config.NumberColumn(format="₹%.2f"),
            "Open": st.column_config.NumberColumn(format="₹%.2f"),
            "PDH": st.column_config.NumberColumn(format="₹%.2f"),
            "PDL": st.column_config.NumberColumn(format="₹%.2f"),
            "Reference Level": st.column_config.NumberColumn(format="₹%.2f"),
            "Monthly Change %": st.column_config.NumberColumn(format="%.2f%%"),
            "Day Change %": st.column_config.NumberColumn(format="%.2f%%"),
            "Distance from Level %": st.column_config.NumberColumn(format="%.2f%%"),
            "PDH Distance %": st.column_config.NumberColumn(format="%.2f%%"),
            "PDL Distance %": st.column_config.NumberColumn(format="%.2f%%"),
            "Wick % Range": st.column_config.NumberColumn(format="%.1f%%"),
        },
        key=key,
    )
    st.download_button(
        f"Download {title} CSV",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name=f"{key}.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"download_{key}",
    )

# Refresh the dashboard during NSE hours and while international futures are active.
now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
is_weekday = now_ist.weekday() < 5
market_open = is_weekday and (
    (now_ist.hour, now_ist.minute) >= (9, 15)
    and (now_ist.hour, now_ist.minute) <= (15, 30)
)
post_close_refresh = is_weekday and (
    (now_ist.hour, now_ist.minute) >= (16, 0)
    and (now_ist.hour, now_ist.minute) <= (16, 30)
)
if is_weekday:
    from streamlit_autorefresh import st_autorefresh
    interval_ms = 60_000 if market_open else 120_000
    st_autorefresh(interval=interval_ms, limit=None, key="trademind_market_refresh")

st.title("📊 TradeMind India | Market Data")
st.caption("Nifty 500 monthly gainers and losers, plus major Indian indices. Data only — no trading strategies or BUY/SELL recommendations. Yahoo Finance data may be delayed or incomplete; verify prices with your broker.")

with st.sidebar:
    st.header("⚙️ Data & liquidity filters")
    min_avg_value_crore = st.number_input("Minimum 20-day average traded value (₹ crore)", min_value=0.0, max_value=100000.0, value=5.0, step=1.0)
    min_latest_value_crore = st.number_input("Minimum latest-session traded value (₹ crore)", min_value=0.0, max_value=100000.0, value=1.0, step=0.5)
    min_avg_volume = st.number_input("Minimum 20-day average volume (shares)", min_value=0, max_value=1_000_000_000, value=0, step=10000)
    min_relative_volume = st.number_input("Minimum relative volume (x)", min_value=0.0, max_value=100.0, value=0.75, step=0.25)
    refresh = st.button("🔄 Refresh market data", use_container_width=True)
    st.caption("Yahoo Finance is an unofficial free data source and may be delayed or incomplete.")

if refresh:
    load_universe.clear()
    download_prices.clear()
    download_intraday.clear()
    download_index_history.clear()
    download_index_intraday.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 daily and intraday prices…"):
        constituents = load_universe()
        if constituents.empty:
            st.error("The Nifty 500 constituent list returned no symbols.")
            st.stop()
        tickers = tuple(constituents["Yahoo Ticker"].tolist())
        prices = download_prices(tickers)
        intraday = download_intraday(tickers) if market_open else {}
        metrics = build_metrics(constituents, prices, intraday)
        index_history = download_index_history()
        index_intraday = download_index_intraday() if market_open else {}
        index_analysis = build_index_analysis(index_history, index_intraday)
except Exception as error:
    st.error(f"Unable to load market data: {error}")
    st.info("Check connectivity and try Refresh. NSE or Yahoo Finance may temporarily rate-limit requests.")
    st.stop()

if metrics.empty:
    st.warning("No usable price history was returned. Try again later.")
    st.stop()

st.header("🇮🇳 Major indices")
if index_analysis.empty:
    st.warning("Index data is currently unavailable from the free Yahoo Finance feed.")
else:
    st.dataframe(index_analysis, use_container_width=True, hide_index=True)
st.caption("Index table shows latest available index prices and previous completed-session pivot levels (S1/S2/R1/R2). These are market data only, not entry signals.")

liquid = metrics[
    (metrics["20D Avg Traded Value ₹"] >= min_avg_value_crore * 10_000_000)
    & (metrics["Today's Traded Value ₹"] >= min_latest_value_crore * 10_000_000)
    & (metrics["20D Avg Volume"] >= min_avg_volume)
    & (metrics["Relative Volume"].fillna(0) >= min_relative_volume)
].copy()

gainers = liquid[liquid["Monthly Change %"] > 0].sort_values(
    ["Monthly Change %", "20D Avg Traded Value ₹"], ascending=[False, False]
).reset_index(drop=True)
losers = liquid[liquid["Monthly Change %"] < 0].sort_values(
    ["Monthly Change %", "20D Avg Traded Value ₹"], ascending=[True, False]
).reset_index(drop=True)

display_columns = [
    "Company", "Symbol", "LTP", "Monthly Change ₹", "Monthly Change %",
    "Day Change %", "Today's Volume", "20D Avg Volume",
    "Relative Volume", "Today's Traded Value ₹", "20D Avg Traded Value ₹",
    "Latest Data Date",
]
st.header("📈 Monthly gainers")
st.caption(f"{len(gainers)} stocks passing the selected liquidity filters, ranked by monthly percentage gain.")
if gainers.empty:
    st.info("No monthly gainers match the current data and liquidity filters.")
else:
    st.dataframe(gainers[[x for x in display_columns if x in gainers.columns]], use_container_width=True, hide_index=True)
    st.download_button("Download monthly gainers CSV", gainers.to_csv(index=False).encode("utf-8"), "trademind_monthly_gainers.csv", "text/csv")

st.divider()
st.header("📉 Monthly losers")
st.caption(f"{len(losers)} stocks passing the selected liquidity filters, ranked by largest monthly percentage loss.")
if losers.empty:
    st.info("No monthly losers match the current data and liquidity filters.")
else:
    st.dataframe(losers[[x for x in display_columns if x in losers.columns]], use_container_width=True, hide_index=True)
    st.download_button("Download monthly losers CSV", losers.to_csv(index=False).encode("utf-8"), "trademind_monthly_losers.csv", "text/csv")

st.caption("Market data only. No trading strategy, entry, stop-loss, target, quantity, BUY/SELL signal or trade logbook is active. Source: Nifty Indices constituent list and Yahoo Finance · " + pd.Timestamp.now(tz="Asia/Kolkata").strftime("Updated: %d %b %Y, %I:%M:%S %p IST"))
st.caption("Source: Nifty Indices constituent list and Yahoo Finance · " + pd.Timestamp.now(tz="Asia/Kolkata").strftime("Updated: %d %b %Y, %I:%M:%S %p IST"))
