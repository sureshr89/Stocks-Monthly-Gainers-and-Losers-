from __future__ import annotations

from datetime import date
from io import StringIO
import os
import time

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
        # used as the completed session for next-day preparation. Before 15:45
        # IST, always exclude today's potentially incomplete daily candle.
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
        allow_today = now_ist.weekday() < 5 and now_ist.time() >= pd.Timestamp("15:45").time()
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
        if not {"Open", "Close", "Volume"}.issubset(frame.columns):
            continue
        valid = frame.dropna(subset=["Open", "Close", "Volume"])
        if valid.empty:
            continue

        # Freeze all monthly-performance and liquidity calculations at the last
        # completed trading session. Today's partial daily candle must not enter
        # the planned gainers/losers list or its liquidity filters.
        # Use today's daily candle only after the NSE closing process has
        # completed. Before 15:45 IST, keep the previous completed session.
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
        allow_today = now_ist.weekday() < 5 and now_ist.time() >= pd.Timestamp("15:45").time()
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



def scan_wick_rejections(
    candidates: pd.DataFrame,
    intraday_data: dict[str, pd.DataFrame],
    wick_side: str,
) -> pd.DataFrame:
    """Find the latest completed 5-minute upper- or lower-wick rejection in monthly movers."""
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    now_naive = now_ist.tz_localize(None)
    rows: list[dict] = []
    if candidates.empty:
        return pd.DataFrame()

    for _, stock in candidates.iterrows():
        ticker = stock["Yahoo Ticker"]
        minute = intraday_data.get(ticker)
        if minute is None or minute.empty:
            continue
        frame = minute.copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
        frame = frame.sort_index()
        frame = frame.loc[frame.index.date == now_ist.date()]
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        if frame.empty:
            continue

        candles = frame.resample(
            "5min", origin="start_day", offset="9h15min", label="left", closed="left"
        ).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        # Only use fully completed 5-minute candles; never classify a forming candle.
        candles = candles.loc[(candles.index + pd.Timedelta(minutes=5)) <= now_naive]
        candles = candles.dropna(subset=["Open", "High", "Low", "Close"])
        if candles.empty:
            continue

        candle = candles.iloc[-1]
        candle_time = candles.index[-1]
        candle_range = float(candle["High"] - candle["Low"])
        if candle_range <= 0:
            continue
        body = abs(float(candle["Close"] - candle["Open"]))
        upper_wick = float(candle["High"] - max(candle["Open"], candle["Close"]))
        lower_wick = float(min(candle["Open"], candle["Close"]) - candle["Low"])
        body_pct = body / candle_range * 100.0
        wick = upper_wick if wick_side == "upper" else lower_wick
        wick_pct = wick / candle_range * 100.0
        # Reject doji-like candles: the real body must be at least 20% of total range.
        if body_pct >= 20.0 and wick >= 2.0 * body and wick_pct >= 40.0:
            rows.append({
                "Company": stock["Company"],
                "Symbol": stock["Symbol"],
                "Monthly Change %": stock["Monthly Change %"],
                "Candle Time": candle_time.strftime("%H:%M"),
                "5m Open": float(candle["Open"]),
                "5m High": float(candle["High"]),
                "5m Low": float(candle["Low"]),
                "5m Close": float(candle["Close"]),
                "Wick Type": "Upper" if wick_side == "upper" else "Lower",
                "Wick ₹": wick,
                "Wick % Range": wick_pct,
                "5m Volume": int(candle.get("Volume", 0)),
                "LTP": float(stock["LTP"]),
                "Yahoo Ticker": ticker,
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["Wick % Range", "Wick ₹"], ascending=[False, False]
        )
    return result

def render_table(title: str, frame: pd.DataFrame, key: str) -> None:
    st.subheader(title)
    if frame.empty:
        st.info("No stocks match these filters right now.")
        return
    display = frame.drop(columns=["Yahoo Ticker"], errors="ignore").copy()
    st.dataframe(
        display, use_container_width=True, hide_index=True, height=560,
        column_config={
            "LTP": st.column_config.NumberColumn(format="₹%.2f"),
            "Open": st.column_config.NumberColumn(format="₹%.2f"),
            "Previous Month Close": st.column_config.NumberColumn(format="₹%.2f"),
            "Monthly Change ₹": st.column_config.NumberColumn(format="₹%.2f"),
            "Monthly Change %": st.column_config.NumberColumn(format="%.2f%%"),
            "Day Change %": st.column_config.NumberColumn(format="%.2f%%"),
            "Today's Volume": st.column_config.NumberColumn(format="%d"),
            "20D Avg Volume": st.column_config.NumberColumn(format="%d"),
            "Today's Traded Value ₹": st.column_config.NumberColumn(format="₹%.0f"),
            "20D Avg Traded Value ₹": st.column_config.NumberColumn(format="₹%.0f"),
            "Relative Volume": st.column_config.NumberColumn(format="%.2fx"),
            "LTP vs Open ₹": st.column_config.NumberColumn(format="₹%.2f"),
            "LTP vs Open %": st.column_config.NumberColumn(format="%.2f%%"),
            "Liquidity Rank": st.column_config.NumberColumn(format="%d"),
            "Today's Activity Rank": st.column_config.NumberColumn(format="%d"),
        },
        key=key,
    )
    csv_bytes = display.to_csv(index=False).encode("utf-8")
    st.download_button(
        f"Download {title} CSV", data=csv_bytes, file_name=f"{key}.csv",
        mime="text/csv", use_container_width=True, key=f"download_{key}",
    )


# Refresh every minute during market hours, then every 5 minutes after
# the closing process so the completed daily candle can populate next-day lists.
now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
is_weekday = now_ist.weekday() < 5
market_open = is_weekday and (
    (now_ist.hour, now_ist.minute) >= (9, 15)
    and (now_ist.hour, now_ist.minute) <= (15, 30)
)
post_close_refresh = is_weekday and (
    (now_ist.hour, now_ist.minute) > (15, 30)
    and (now_ist.hour, now_ist.minute) <= (16, 30)
)
if market_open or post_close_refresh:
    from streamlit_autorefresh import st_autorefresh
    interval_ms = 60_000 if market_open else 5 * 60_000
    st_autorefresh(interval=interval_ms, limit=None, key="nse_market_minute_refresh")

st.title("📈 Nifty 500 Monthly Gainers & Losers")

st.caption("Intraday LTP refreshes every 1 minute during NSE regular trading hours. After the closing process (15:45 IST), monthly rankings refresh every 5 minutes through 16:30 IST for next-session preparation, subject to Yahoo Finance data availability.")

with st.sidebar:
    st.header("⚙️ Scanner settings")
    min_avg_value_crore = st.number_input(
        "Minimum 20-day average traded value (₹ crore)",
        min_value=0.0, max_value=100000.0, value=5.0, step=1.0,
        help="Higher threshold favors consistently liquid stocks; based on average daily Close × Volume over 20 sessions.",
    )
    min_latest_value_crore = st.number_input(
        "Minimum latest-session traded value (₹ crore)",
        min_value=0.0, max_value=100000.0, value=1.0, step=0.5,
        help="Requires meaningful traded value in the latest available session.",
    )
    min_avg_volume = st.number_input(
        "Minimum 20-day average volume (shares)",
        min_value=0, max_value=1_000_000_000, value=0, step=10000,
    )
    min_relative_volume = st.number_input(
        "Minimum relative volume (x)", min_value=0.0, max_value=100.0,
        value=0.75, step=0.25,
        help="Latest available session volume divided by 20-session average volume; above 1 means higher-than-usual activity.",
    )
    rows_per_table = st.slider("Maximum rows per table", 10, 200, 50, 10)
    refresh = st.button("🔄 Refresh market data", use_container_width=True)
    st.divider()
    st.caption("Daily price cache: 5 minutes · Universe cache: 15 minutes")
    st.caption("One-minute Yahoo bars are indicative and may be delayed or unavailable. Confirm live prices, spreads, and order-book depth with your broker.")

if refresh:
    load_universe.clear()
    download_prices.clear()
    download_intraday.clear()
    download_index_daily.clear()
    download_index_intraday.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 constituents…"):
        constituents = load_universe()
    if constituents.empty:
        st.error("The Nifty 500 constituent list returned no symbols.")
        st.stop()
    tickers = tuple(constituents["Yahoo Ticker"].tolist())
    with st.spinner(f"Loading daily history for {len(constituents)} Nifty 500 stocks…"):
        prices = download_prices(tickers)
    intraday = {}
    if market_open:
        with st.spinner("Refreshing one-minute prices…"):
            intraday = download_intraday(tickers)
    metrics = build_metrics(constituents, prices, intraday)
    index_daily = download_index_daily()
    index_intraday = download_index_intraday() if market_open else {}
    index_snapshot = build_index_snapshot(index_daily, index_intraday, market_open)
except Exception as error:
    st.error(f"Unable to load market data: {error}")
    st.info("Check connectivity and try Refresh. NSE or Yahoo Finance may temporarily rate-limit requests.")
    st.stop()

st.subheader("🇮🇳 Market Indices")
if index_snapshot:
    index_cols = st.columns(3)
    for col, index_name in zip(index_cols, ["Nifty 50", "Nifty 100", "Nifty 500"]):
        quote = index_snapshot.get(index_name)
        with col:
            if quote:
                col.metric(
                    index_name,
                    f'{quote["LTP"]:,.2f}',
                    f'{quote["Change"]:+,.2f} ({quote["Change %"]:+.2f}%)',
                )
                col.caption(
                    f'Open: {quote["Open"]:,.2f} · Previous close: {quote["Previous Close"]:,.2f} · '
                    f'Latest bar: {quote["Latest Bar"]}'
                )
            else:
                col.warning(f"{index_name} data is temporarily unavailable.")
else:
    st.warning("Nifty 50 / Nifty 100 index data is temporarily unavailable from Yahoo Finance.")

if metrics.empty:
    st.warning("No usable price history was returned. Try again later.")
    st.stop()

liquid = metrics[
    (metrics["20D Avg Traded Value ₹"] >= min_avg_value_crore * 10_000_000)
    & (metrics["Today's Traded Value ₹"] >= min_latest_value_crore * 10_000_000)
    & (metrics["20D Avg Volume"] >= min_avg_volume)
    & (metrics["Relative Volume"].fillna(0) >= min_relative_volume)
].copy()

# Monthly gainers and losers are ranked only by monthly percentage change.
qualified = liquid.copy()
gainer_candidates = qualified[qualified["Monthly Change %"] > 0]
loser_candidates = qualified[qualified["Monthly Change %"] < 0]

gainers = gainer_candidates.sort_values(
    ["Monthly Change %", "20D Avg Traded Value ₹"],
    ascending=[False, False],
).head(rows_per_table)
losers = loser_candidates.sort_values(
    ["Monthly Change %", "20D Avg Traded Value ₹"],
    ascending=[True, False],
).head(rows_per_table)

# Buy-side lower wicks are scanned only in monthly gainers; sell-side upper wicks only in monthly losers.
lower_wick_gainers = scan_wick_rejections(gainer_candidates, intraday, "lower") if market_open else pd.DataFrame()
upper_wick_losers = scan_wick_rejections(loser_candidates, intraday, "upper") if market_open else pd.DataFrame()

a, b, c, d = st.columns(4)
a.metric("Nifty 500 constituents", f"{len(constituents):,}")
b.metric("Stocks with price data", f"{len(metrics):,}")
c.metric("Stocks passing liquidity filters", f"{len(qualified):,}")
d.metric("Latest available data date", str(metrics["Latest Data Date"].max()))

if market_open:
    st.info("Live-session view: monthly gainers and losers are ranked by monthly percentage change using the previous completed trading session. LTP updates during market hours; liquidity rankings use completed daily data.")
else:
    st.info("Planning view: monthly gainers and losers are ranked by the latest completed trading session. LTP, monthly performance and liquidity metrics are shown without any breakout filter.")

loser_tab, gainer_tab, wick_tab, all_tab, methodology_tab = st.tabs(
    ["🔻 Monthly Losers", "🚀 Monthly Gainers", "🕯️ 5m Wick Reversals", "📋 All qualifying stocks", "ℹ️ Methodology"]
)
with loser_tab:
    render_table("Monthly Losers · biggest loss first", losers, "nifty500_monthly_losers")
with gainer_tab:
    render_table("Monthly Gainers · biggest gain first", gainers, "nifty500_monthly_gainers")
with wick_tab:
    st.caption("Buy-side: long lower wicks among Monthly Gainers. Sell-side: long upper wicks among Monthly Losers. Only the latest completed 5-minute candle per stock is checked. Doji-like candles are excluded: the body must be at least 20% of the candle range, and the wick must be at least 2× the body and at least 40% of the range.")
    if not market_open:
        st.info("The 5-minute scanner runs during NSE market hours. Open the app during market hours to see today's completed 5-minute rejection candles.")
    buy_tab, sell_tab = st.tabs(["🟢 Buy-side · Lower Wicks / Gainers", "🔴 Sell-side · Upper Wicks / Losers"])
    with buy_tab:
        render_table("5-minute lower-wick signals · Monthly Gainers", lower_wick_gainers, "monthly_gainers_5m_lower_wicks")
    with sell_tab:
        render_table("5-minute upper-wick signals · Monthly Losers", upper_wick_losers, "monthly_losers_5m_upper_wicks")
with all_tab:
    all_rows = qualified.sort_values(
        ["Today's Traded Value ₹", "20D Avg Traded Value ₹"], ascending=[False, False]
    ).head(500)
    render_table("Most active qualifying stocks · latest traded value first", all_rows, "nifty500_filtered_stocks")
with methodology_tab:
    st.markdown(
        """
        ### Monthly return (previous trading day only)
        (Previous completed trading session Close − previous calendar month's final available Close)
        ÷ previous calendar month's final available Close × 100. Today's partial session is excluded.

        ### LTP distance from Open
        LTP vs Open ₹ = latest available Close − latest available session Open.
        LTP vs Open % = (latest available Close − Open) / Open × 100.
        Positive means above Open; negative means below Open. Neither direction is filtered out.

        ### Liquidity
        - **20-day average traded value:** average of daily Close × Volume across the latest 20 available sessions.
        - **20-day average volume:** average shares traded per session across those sessions.
        - **Relative volume:** previous completed session volume divided by the 20-session average daily volume.
        - **Activity rank:** ranked by previous completed session traded value. **Liquidity rank:** ranked by the 20-session average traded value.

        ### Data limitations
        - Yahoo Finance through yfinance is an unofficial data source; data can be delayed,
          incomplete, rate-limited, or unavailable for some symbols.
        - During regular NSE hours the app requests one-minute Yahoo Finance bars for LTP, today's Open, and the 5-minute wick-reversal scanner. The page reruns every 60 seconds. This is not an exchange-grade live feed; Yahoo can delay, omit, or rate-limit updates. Outside market hours, no current-session breakout signal is available.
        - A stock is omitted when its prior-month closing baseline is not present in the downloaded history.
        - Average traded value is a liquidity proxy, not exchange-reported turnover. Monthly returns, average liquidity, and latest-session activity metrics use completed daily sessions only; today's partial session is excluded.
        - High turnover does not guarantee tight bid-ask spreads, order-book depth, execution quality, or suitability for an individual trader. Confirm live quotes, spreads, and depth with your broker.
        - This is a screening aid, not a recommendation or investment advice.
        """
    )

st.caption(
    "Sources: Nifty Indices constituent CSV and Yahoo Finance | "
    + pd.Timestamp.now(tz="Asia/Kolkata").strftime("App calculation: %d %b %Y, %I:%M:%S %p IST")
)
