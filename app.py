from __future__ import annotations

from datetime import date
from io import StringIO
import os
import time
import html

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Nifty 500 Monthly Movers", page_icon="📈", layout="wide")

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


INDEX_TICKERS = {"Nifty 50": "^NSEI", "Nifty 100": "^CNX100", "Nifty 500": "^CRSLDX"}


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
        volume = float(latest["Volume"])
        current_value = ltp * volume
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

        # Monthly ranking is deliberately fixed to the previous completed close.
        monthly_change = float(latest["Close"]) - previous_close
        monthly_pct = monthly_change / previous_close * 100.0
        day_pct = (ltp - open_price) / open_price * 100.0
        last_20 = completed.tail(20)
        avg_value = float((last_20["Close"].astype(float) * last_20["Volume"].astype(float)).mean())
        avg_volume = float(last_20["Volume"].astype(float).mean())
        relative_volume = volume / avg_volume if avg_volume > 0 else float("nan")

        rows.append({
            "Company": company, "Symbol": symbol, "LTP": ltp, "Open": open_price,
            "Previous Month Close": previous_close,
            "PDH": float(latest["High"]), "PDL": float(latest["Low"]),
            "Monthly Change ₹": monthly_change, "Monthly Change %": monthly_pct,
            "LTP vs Open ₹": ltp - open_price, "LTP vs Open %": day_pct,
            "Day Change %": day_pct, "Today's Volume": int(volume),
            "20D Avg Volume": int(avg_volume), "Today's Traded Value ₹": current_value,
            "20D Avg Traded Value ₹": avg_value, "Relative Volume": relative_volume,
            "Latest Data Date": latest_date.isoformat(), "Yahoo Ticker": ticker,
        })
    metrics = pd.DataFrame(rows)
    if not metrics.empty:
        metrics["Liquidity Rank"] = metrics["20D Avg Traded Value ₹"].rank(method="min", ascending=False).astype(int)
        metrics["Today's Activity Rank"] = metrics["Today's Traded Value ₹"].rank(method="min", ascending=False).astype(int)
    return metrics



def scan_wick_rejections(candidates, intraday_data, wick_side, level_kind, proximity_pct):
    """Latest completed 5m wick rejection at an opening-range or prior-day level."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    now_naive = now.tz_localize(None)
    rows = []
    for _, stock in candidates.iterrows():
        minute = intraday_data.get(stock["Yahoo Ticker"])
        if minute is None or minute.empty:
            continue
        frame = minute.copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
        frame = frame.sort_index()
        frame = frame.loc[frame.index.date == now.date()].dropna(subset=["Open","High","Low","Close"])
        if frame.empty:
            continue
        if level_kind == "ORB":
            opening = frame.between_time("09:15", "09:29")
            if opening.empty or now.time() < pd.Timestamp("09:30").time():
                continue
            level = float(opening["High"].max() if wick_side == "upper" else opening["Low"].min())
        else:
            level = float(stock.get(level_kind, float("nan")))
        if pd.isna(level) or level <= 0:
            continue
        candles = frame.resample("5min", origin="start_day", offset="9h15min", label="left", closed="left").agg(
            {"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"})
        candles = candles.loc[(candles.index + pd.Timedelta(minutes=5)) <= now_naive].dropna(subset=["Open","High","Low","Close"])
        if candles.empty:
            continue
        candle = candles.iloc[-1]
        candle_range = float(candle["High"] - candle["Low"])
        if candle_range <= 0:
            continue
        body = abs(float(candle["Close"] - candle["Open"]))
        wick = float(candle["High"] - max(candle["Open"],candle["Close"])) if wick_side == "upper" else float(min(candle["Open"],candle["Close"]) - candle["Low"])
        wick_pct = wick / candle_range * 100
        if body / candle_range * 100 < 20 or wick < 2 * body or wick_pct < 40:
            continue
        extreme = float(candle["High"] if wick_side == "upper" else candle["Low"])
        distance = abs(extreme - level) / level * 100
        if distance > proximity_pct:
            continue
        rows.append({"Company":stock["Company"],"Symbol":stock["Symbol"],"Monthly Change %":stock["Monthly Change %"],
            "Reference Level":level,"Distance from Level %":distance,"Candle Time":candles.index[-1].strftime("%H:%M"),
            "5m Open":float(candle["Open"]),"5m High":float(candle["High"]),"5m Low":float(candle["Low"]),
            "5m Close":float(candle["Close"]),"Wick Type":"Upper" if wick_side=="upper" else "Lower",
            "Wick ₹":wick,"Wick % Range":wick_pct,"5m Volume":int(candle.get("Volume",0)),
            "LTP":float(stock["LTP"]),"Yahoo Ticker":stock["Yahoo Ticker"]})
    result=pd.DataFrame(rows)
    if not result.empty:
        result=result.sort_values(["Distance from Level %","Wick % Range"],ascending=[True,False])
    return result


def scan_engulfing(candidates, intraday_data, pattern):
    """Find a bullish or bearish real-body engulfing pattern in the latest two completed 5m candles."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    now_naive = now.tz_localize(None)
    rows = []
    for _, stock in candidates.iterrows():
        minute = intraday_data.get(stock["Yahoo Ticker"])
        if minute is None or minute.empty:
            continue
        frame = minute.copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
        frame = frame.sort_index()
        frame = frame.loc[frame.index.date == now.date()].dropna(subset=["Open", "High", "Low", "Close"])
        if frame.empty:
            continue
        candles = frame.resample(
            "5min", origin="start_day", offset="9h15min", label="left", closed="left"
        ).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        candles = candles.loc[
            (candles.index + pd.Timedelta(minutes=5)) <= now_naive
        ].dropna(subset=["Open", "High", "Low", "Close"])
        if len(candles) < 2:
            continue
        previous = candles.iloc[-2]
        current = candles.iloc[-1]
        prev_open, prev_close = float(previous["Open"]), float(previous["Close"])
        curr_open, curr_close = float(current["Open"]), float(current["Close"])
        if pattern == "bullish":
            matched = prev_close < prev_open and curr_close > curr_open and curr_open <= prev_close and curr_close >= prev_open
        else:
            matched = prev_close > prev_open and curr_close < curr_open and curr_open >= prev_close and curr_close <= prev_open
        if not matched:
            continue
        rows.append({
            "Company": stock["Company"], "Symbol": stock["Symbol"],
            "Monthly Change %": stock["Monthly Change %"],
            "Previous 5m Open": prev_open, "Previous 5m Close": prev_close,
            "Engulfing 5m Open": curr_open, "Engulfing 5m Close": curr_close,
            "Engulfing 5m High": float(current["High"]), "Engulfing 5m Low": float(current["Low"]),
            "Candle Time": candles.index[-1].strftime("%H:%M"),
            "LTP": float(stock["LTP"]), "5m Volume": int(current.get("Volume", 0)),
            "Yahoo Ticker": stock["Yahoo Ticker"],
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["Monthly Change %", "Symbol"], ascending=[False, True] if pattern == "bullish" else [True, True])
    return result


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

# Refresh live scanners every minute during market hours. After 16:00 IST,
# refresh every 5 minutes so the completed session can update monthly lists.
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
if market_open or post_close_refresh:
    from streamlit_autorefresh import st_autorefresh
    interval_ms = 60_000 if market_open else 5 * 60_000
    st_autorefresh(interval=interval_ms, limit=None, key="nse_market_minute_refresh")

st.title("📊 TradeMind India | Monthly Gainers & Losers")
st.caption("Only two tables are displayed: liquidity-qualified monthly gainers and monthly losers. Monthly performance uses the latest completed trading session; LTP updates during market hours when Yahoo Finance intraday data is available.")

with st.sidebar:
    st.header("⚙️ Table settings")
    min_avg_value_crore = st.number_input(
        "Minimum 20-day average traded value (₹ crore)",
        min_value=0.0, max_value=100000.0, value=5.0, step=1.0,
    )
    min_latest_value_crore = st.number_input(
        "Minimum latest-session traded value (₹ crore)",
        min_value=0.0, max_value=100000.0, value=1.0, step=0.5,
    )
    min_avg_volume = st.number_input(
        "Minimum 20-day average volume (shares)",
        min_value=0, max_value=1_000_000_000, value=0, step=10000,
    )
    min_relative_volume = st.number_input(
        "Minimum relative volume (x)", min_value=0.0, max_value=100.0,
        value=0.75, step=0.25,
    )
    rows_per_table = st.slider("Maximum rows per table", 10, 200, 50, 10)
    refresh = st.button("🔄 Refresh market data", use_container_width=True)
    st.caption("Daily price cache: 5 minutes · Universe cache: 15 minutes")
    st.caption("Yahoo Finance data may be delayed or incomplete. Verify prices with your broker.")

if refresh:
    load_universe.clear()
    download_prices.clear()
    download_intraday.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 prices…"):
        constituents = load_universe()
        if constituents.empty:
            st.error("The Nifty 500 constituent list returned no symbols.")
            st.stop()
        tickers = tuple(constituents["Yahoo Ticker"].tolist())
        prices = download_prices(tickers)
        intraday = download_intraday(tickers) if market_open else {}
        metrics = build_metrics(constituents, prices, intraday)
except Exception as error:
    st.error(f"Unable to load market data: {error}")
    st.info("Check connectivity and try Refresh. NSE or Yahoo Finance may temporarily rate-limit requests.")
    st.stop()

if metrics.empty:
    st.warning("No usable price history was returned. Try again later.")
    st.stop()

liquid = metrics[
    (metrics["20D Avg Traded Value ₹"] >= min_avg_value_crore * 10_000_000)
    & (metrics["Today's Traded Value ₹"] >= min_latest_value_crore * 10_000_000)
    & (metrics["20D Avg Volume"] >= min_avg_volume)
    & (metrics["Relative Volume"].fillna(0) >= min_relative_volume)
].copy()

gainers = liquid[liquid["Monthly Change %"] > 0].sort_values(
    ["Monthly Change %", "20D Avg Traded Value ₹"], ascending=[False, False]
).head(rows_per_table)
losers = liquid[liquid["Monthly Change %"] < 0].sort_values(
    ["Monthly Change %", "20D Avg Traded Value ₹"], ascending=[True, False]
).head(rows_per_table)

st.subheader(f"📈 Monthly Gainers ({len(gainers)})")
render_table("Monthly Gainers", gainers, "monthly_gainers")
st.divider()
st.subheader(f"📉 Monthly Losers ({len(losers)})")
render_table("Monthly Losers", losers, "monthly_losers")

st.caption(
    "Source: Nifty Indices constituent list and Yahoo Finance · "
    + pd.Timestamp.now(tz="Asia/Kolkata").strftime("Updated: %d %b %Y, %I:%M:%S %p IST")
)
