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


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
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


def build_metrics(universe: pd.DataFrame, price_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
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

        # Yahoo's latest daily Close is used as the LTP proxy; it is not a live tick.
        latest = valid.iloc[-1]
        latest_date = pd.Timestamp(valid.index[-1]).date()
        previous_month = valid.loc[valid.index < first_day_this_month]
        if previous_month.empty:
            continue
        previous_close = float(previous_month.iloc[-1]["Close"])
        ltp = float(latest["Close"])
        open_price = float(latest["Open"])
        volume = float(latest["Volume"])
        if previous_close <= 0 or open_price <= 0:
            continue

        monthly_change = ltp - previous_close
        monthly_pct = monthly_change / previous_close * 100.0
        day_pct = (ltp - open_price) / open_price * 100.0
        last_20 = valid.tail(20)
        avg_value = float((last_20["Close"].astype(float) * last_20["Volume"].astype(float)).mean())
        avg_volume = float(last_20["Volume"].astype(float).mean())
        current_value = ltp * volume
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


st.title("📈 Nifty 500 Monthly Gainers & Losers")
st.caption("Nifty 500 monthly movers • Liquidity-first intraday screening • Yahoo Finance daily OHLCV")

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
    st.caption(f"Cache duration: {CACHE_TTL // 60} minutes")
    st.caption("Yahoo daily bars are not guaranteed live ticks. Confirm live prices, spreads, and order-book depth with your broker.")

if refresh:
    load_universe.clear()
    download_prices.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 constituents…"):
        constituents = load_universe()
    if constituents.empty:
        st.error("The Nifty 500 constituent list returned no symbols.")
        st.stop()
    with st.spinner(f"Downloading daily prices for {len(constituents)} stocks from Yahoo Finance…"):
        prices = download_prices(tuple(constituents["Yahoo Ticker"].tolist()))
    metrics = build_metrics(constituents, prices)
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

# Keep both sides of the Open; display the distance rather than filtering by it.
qualified = liquid.copy()
losers = qualified[qualified["Monthly Change %"] < 0].sort_values(
    ["Monthly Change %", "Today's Traded Value ₹", "20D Avg Traded Value ₹"],
    ascending=[True, False, False],
).head(rows_per_table)
gainers = qualified[qualified["Monthly Change %"] > 0].sort_values(
    ["Monthly Change %", "Today's Traded Value ₹", "20D Avg Traded Value ₹"],
    ascending=[False, False, False],
).head(rows_per_table)

a, b, c, d = st.columns(4)
a.metric("Nifty 500 constituents", f"{len(constituents):,}")
b.metric("Stocks with price data", f"{len(metrics):,}")
c.metric("Stocks passing liquidity filters", f"{len(qualified):,}")
d.metric("Latest available data date", str(metrics["Latest Data Date"].max()))

st.info("No LTP/Open direction filter. LTP vs Open shows the ₹ and % distance. Liquidity filters prioritize 20-day turnover, latest-session traded value, and above-normal volume. Monthly return ranks first; active traded value breaks ties.")

loser_tab, gainer_tab, all_tab, methodology_tab = st.tabs(
    ["🔻 Monthly Losers", "🚀 Monthly Gainers", "📋 All qualifying stocks", "ℹ️ Methodology"]
)
with loser_tab:
    render_table("Monthly Losers · biggest loss first", losers, "nifty500_monthly_losers")
with gainer_tab:
    render_table("Monthly Gainers · biggest gain first", gainers, "nifty500_monthly_gainers")
with all_tab:
    all_rows = qualified.sort_values(
        ["Today's Traded Value ₹", "20D Avg Traded Value ₹"], ascending=[False, False]
    ).head(500)
    render_table("Most active qualifying stocks · latest traded value first", all_rows, "nifty500_filtered_stocks")
with methodology_tab:
    st.markdown(
        """
        ### Monthly return
        (Latest available daily Close − previous calendar month's final available Close)
        ÷ previous calendar month's final available Close × 100.

        ### LTP distance from Open
        LTP vs Open ₹ = latest available Close − latest available session Open.
        LTP vs Open % = (latest available Close − Open) / Open × 100.
        Positive means above Open; negative means below Open. Neither direction is filtered out.

        ### Liquidity
        - **20-day average traded value:** average of daily Close × Volume across the latest 20 available sessions.
        - **20-day average volume:** average shares traded per session across those sessions.
        - **Relative volume:** latest available session's volume divided by 20-day average volume.
        - **Activity rank:** ranked by latest-session traded value. **Liquidity rank:** ranked by 20-day average traded value.

        ### Data limitations
        - Yahoo Finance through yfinance is an unofficial data source; data can be delayed,
          incomplete, rate-limited, or unavailable for some symbols.
        - LTP is the latest available daily Close, not a guaranteed live tick. The latest daily candle may be incomplete during market hours, delayed, or from the previous session.
        - A stock is omitted when its prior-month closing baseline is not present in the downloaded history.
        - Average traded value is a liquidity proxy, not exchange-reported turnover. Daily volume may be incomplete during market hours; relative volume is not normalized for time of day.
        - High turnover does not guarantee tight bid-ask spreads, order-book depth, execution quality, or suitability for an individual trader. Confirm live quotes, spreads, and depth with your broker.
        - This is a screening aid, not a recommendation or investment advice.
        """
    )

st.caption(
    "Sources: Nifty Indices constituent CSV and Yahoo Finance | "
    + pd.Timestamp.now(tz="Asia/Kolkata").strftime("App calculation: %d %b %Y, %I:%M:%S %p IST")
)
