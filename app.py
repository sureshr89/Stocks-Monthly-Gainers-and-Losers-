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

st.markdown("""
<style>
/* Only adjust the scanner dashboard; leave Streamlit's page and index columns untouched. */
@media(max-width:768px) {
  .st-key-scanner_dashboard { width:100% !important; max-width:100% !important; min-width:0 !important; overflow:hidden !important; }
  .st-key-scanner_dashboard [data-testid="stHorizontalBlock"] {
    display:flex !important; flex-direction:row !important; flex-wrap:nowrap !important;
    width:100% !important; max-width:100% !important; min-width:0 !important;
    gap:8px !important; box-sizing:border-box !important;
  }
  .st-key-scanner_dashboard [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    flex:1 1 0% !important; width:0 !important; max-width:50% !important;
    min-width:0 !important; box-sizing:border-box !important; overflow:hidden !important;
  }
  .st-key-scanner_dashboard [data-testid="stVerticalBlock"],
  .st-key-scanner_dashboard [data-testid="stElementContainer"],
  .st-key-scanner_dashboard [data-testid="stMarkdownContainer"] {
    min-width:0 !important; max-width:100% !important; box-sizing:border-box !important;
  }
  .st-key-scanner_dashboard h3 {
    font-size:clamp(.82rem, 2.8vw, 1.05rem) !important;
    line-height:1.2 !important; overflow-wrap:anywhere !important;
  }
  .st-key-scanner_dashboard [data-testid="stMetricValue"] {
    font-size:clamp(1.05rem, 3.6vw, 1.45rem) !important;
  }
  .st-key-scanner_dashboard [data-testid="stButton"],
  .st-key-scanner_dashboard [data-testid="stButton"] button {
    width:100% !important; min-width:0 !important; box-sizing:border-box !important;
    white-space:normal !important; overflow-wrap:anywhere !important;
    padding:.4rem .2rem !important; font-size:clamp(.65rem, 2.3vw, .78rem) !important;
  }
  .st-key-scanner_dashboard [data-testid="stMarkdownContainer"] p {
    font-size:clamp(.65rem, 2.3vw, .78rem) !important; overflow-wrap:anywhere !important;
  }
}

/* Consistent polished typography and card styling across dashboards. */
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper],
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper],
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] {
  border-radius:16px !important;
  border:1px solid rgba(128,128,128,.28) !important;
  background:linear-gradient(145deg,rgba(128,128,128,.09),rgba(128,128,128,.025)) !important;
  box-shadow:0 3px 12px rgba(0,0,0,.06) !important;
}
.st-key-index_dashboard [data-testid="stMetricLabel"],
.st-key-scanner_dashboard [data-testid="stMetricLabel"],
.st-key-universe_summary [data-testid="stMetricLabel"] {
  font-size:clamp(.76rem,2.5vw,.9rem) !important;
  font-weight:650 !important;
  line-height:1.3 !important;
}
.st-key-index_dashboard [data-testid="stMetricValue"],
.st-key-universe_summary [data-testid="stMetricValue"] {
  font-size:clamp(1.25rem,4vw,1.8rem) !important;
  font-weight:750 !important;
}
.st-key-scanner_dashboard h3 {
  font-size:clamp(.95rem,3vw,1.2rem) !important;
  font-weight:750 !important;
  line-height:1.25 !important;
  letter-spacing:-.02em !important;
}
.st-key-scanner_dashboard [data-testid="stButton"] button {
  border-radius:10px !important;
  font-weight:700 !important;
  min-height:42px !important;
}

/* Match typography across every dashboard card on desktop and mobile. */
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper"] h3,
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"] h3,
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] h3 {
  font-size:16px !important;
  line-height:1.25 !important;
  font-weight:700 !important;
}
.st-key-index_dashboard [data-testid="stMarkdownContainer"] strong,
.st-key-scanner_dashboard [data-testid="stMarkdownContainer"] strong,
.st-key-universe_summary [data-testid="stMarkdownContainer"] strong {
  font-size:16px !important;
  line-height:1.25 !important;
  font-weight:700 !important;
}
.st-key-index_dashboard [data-testid="stCaptionContainer"],
.st-key-scanner_dashboard [data-testid="stCaptionContainer"],
.st-key-universe_summary [data-testid="stCaptionContainer"] {
  font-size:12px !important;
  line-height:1.35 !important;
}
.st-key-index_dashboard [data-testid="stMetricLabel"],
.st-key-scanner_dashboard [data-testid="stMetricLabel"],
.st-key-universe_summary [data-testid="stMetricLabel"] {
  font-size:13px !important;
  line-height:1.3 !important;
  font-weight:600 !important;
}
.st-key-index_dashboard [data-testid="stMetricValue"],
.st-key-scanner_dashboard [data-testid="stMetricValue"],
.st-key-universe_summary [data-testid="stMetricValue"] {
  font-size:24px !important;
  line-height:1.15 !important;
  font-weight:750 !important;
}
.st-key-scanner_dashboard [data-testid="stButton"] button {
  font-size:13px !important;
  line-height:1.25 !important;
}
/* No section-specific heading overrides: all card titles share the same 16px style. */

/* Final shared card typography: identical font family, heading, label and value sizes. */
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper"],
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"],
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif !important;
}
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper"] h3,
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"] h3,
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] h3,
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper"] strong,
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"] strong,
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] strong {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif !important;
  font-size: 16px !important;
  font-weight: 700 !important;
  line-height: 1.3 !important;
  letter-spacing: 0 !important;
}
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricLabel"],
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricLabel"],
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricLabel"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  line-height: 1.3 !important;
}
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricValue"],
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricValue"],
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricValue"],
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricValue"] p,
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricValue"] div {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif !important;
  font-size: 18px !important;
  font-weight: 700 !important;
  line-height: 1.2 !important;
}
.st-key-index_dashboard [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCaptionContainer"],
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCaptionContainer"],
.st-key-universe_summary [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCaptionContainer"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif !important;
  font-size: 12px !important;
  line-height: 1.4 !important;
}
.st-key-scanner_dashboard [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stButton"] button {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  line-height: 1.3 !important;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 TradeMind India | Nifty 500 Scanner")

st.caption("Intraday LTP refreshes every 1 minute during NSE regular trading hours. Live scanners refresh every minute during NSE market hours. Monthly Gainers and Losers update from the completed daily session after 16:00 IST and remain fixed until the next trading day's 16:00 IST update, subject to Yahoo Finance data availability.")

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
    pdh_pdl_distance = st.number_input("PDH / PDL proximity (%)", min_value=0.1, max_value=3.0, value=0.5, step=0.1)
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

with st.container(key="index_dashboard"):
    st.subheader("🇮🇳 Market Indices")
    if index_snapshot:
        index_cols = st.columns(2, gap="small")
        for index_number, index_name in enumerate(["🇮🇳 Nifty 50", "📊 Nifty 100", "🏢 Nifty 500"]):
            quote = index_snapshot.get(index_name)
            with index_cols[index_number % 2]:
                with st.container(border=True):
                    st.markdown(f"**{index_name}**")
                    if quote:
                        st.metric("💹 Index LTP", f'{quote["LTP"]:,.2f}',
                                  f'{quote["Change"]:+,.2f} ({quote["Change %"]:+.2f}%)')
                        st.caption(f'Open {quote["Open"]:,.2f} · Previous close {quote["Previous Close"]:,.2f}')
                        st.caption(f'Latest update: {quote["Latest Bar"]}')
                    else:
                        st.warning("Index data is temporarily unavailable.")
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

# The first four scanners use only monthly gainers and losers that passed
# the liquidity filters; flat monthly performers are excluded.
mover_universe = pd.concat([gainer_candidates, loser_candidates]).drop_duplicates("Symbol").copy()
orb_upper_wicks = scan_wick_rejections(mover_universe,intraday,"upper","ORB",pdh_pdl_distance) if market_open else pd.DataFrame()
orb_lower_wicks = scan_wick_rejections(mover_universe,intraday,"lower","ORB",pdh_pdl_distance) if market_open else pd.DataFrame()
pdh_upper_wicks = scan_wick_rejections(mover_universe,intraday,"upper","PDH",pdh_pdl_distance) if market_open else pd.DataFrame()
pdl_lower_wicks = scan_wick_rejections(mover_universe,intraday,"lower","PDL",pdh_pdl_distance) if market_open else pd.DataFrame()
bullish_engulfing = scan_engulfing(gainer_candidates, intraday, "bullish") if market_open else pd.DataFrame()
bearish_engulfing = scan_engulfing(loser_candidates, intraday, "bearish") if market_open else pd.DataFrame()

pdh_stocks = mover_universe.copy()
pdh_stocks["PDH Distance %"] = (pdh_stocks["LTP"] - pdh_stocks["PDH"]).abs() / pdh_stocks["PDH"] * 100
pdh_stocks = pdh_stocks[pdh_stocks["PDH Distance %"] <= pdh_pdl_distance].sort_values("PDH Distance %")
pdl_stocks = mover_universe.copy()
pdl_stocks["PDL Distance %"] = (pdl_stocks["LTP"] - pdl_stocks["PDL"]).abs() / pdl_stocks["PDL"] * 100
pdl_stocks = pdl_stocks[pdl_stocks["PDL Distance %"] <= pdh_pdl_distance].sort_values("PDL Distance %")

with st.container(key="universe_summary"):
    with st.container(border=True):
        st.markdown("**📊 Nifty 500 Universe Summary**")
        summary_top = st.columns(2, gap="small")
        summary_top[0].metric("🏢 Constituents", f"{len(constituents):,}")
        summary_top[1].metric("📈 Stocks with price data", f"{len(metrics):,}")
        summary_bottom = st.columns(2, gap="small")
        summary_bottom[0].metric("💧 Passing liquidity filters", f"{len(qualified):,}")
        summary_bottom[1].metric("🗓️ Latest data date", str(metrics["Latest Data Date"].max()))

if market_open:
    st.info("Live-session view: monthly gainers and losers are ranked by monthly percentage change using the previous completed trading session. LTP updates during market hours; liquidity rankings use completed daily data.")
else:
    st.info("Planning view: monthly gainers and losers are ranked by the latest completed trading session. LTP, monthly performance and liquidity metrics are shown without any breakout filter.")

# Six-card navigation keeps each scanner independent and easy to reach on mobile.
sections = {
    "orb_upper": ("🕯️ Upper Wick + 15m ORB", "Upper-wick rejection near opening-range high", orb_upper_wicks),
    "orb_lower": ("🕯️ Lower Wick + 15m ORB", "Lower-wick rejection near opening-range low", orb_lower_wicks),
    "pdh_wick": ("🔺 5m Upper Wick at PDH", "Upper-wick rejection near previous day high", pdh_upper_wicks),
    "pdl_wick": ("🔻 5m Lower Wick at PDL", "Lower-wick rejection near previous day low", pdl_lower_wicks),
    "pdh": ("📍 LTP Near PDH", "Near previous day high", pdh_stocks),
    "pdl": ("📍 LTP Near PDL", "Near previous day low", pdl_stocks),
    "losers": ("📉 Monthly Losers", "Monthly fall ranking", losers),
    "gainers": ("📈 Monthly Gainers", "Monthly rise ranking", gainers),
    "bullish_engulfing": ("🟢 Bullish Engulfing – Gainers", "Bullish 5m engulfing pattern in monthly gainers", bullish_engulfing),
    "bearish_engulfing": ("🔴 Bearish Engulfing – Losers", "Bearish 5m engulfing pattern in monthly losers", bearish_engulfing),
}
# Keep card selection in Streamlit session state so tables open inline, not as a new page.
if st.session_state.get("active_section") not in sections:
    st.session_state.active_section = None

st.markdown("""
<style>
/* Use CSS Grid on Streamlit's two-column row: fixed equal tracks prevent mobile flex overflow. */
@media(max-width:768px) {
  .st-key-index_dashboard [data-testid="stHorizontalBlock"],
  .st-key-scanner_dashboard [data-testid="stHorizontalBlock"],
  .st-key-universe_summary [data-testid="stHorizontalBlock"] {
    display:grid !important;
    grid-template-columns:repeat(2,minmax(0,1fr)) !important;
    grid-auto-flow:row !important;
    gap:8px !important;
    width:100% !important;
    max-width:100% !important;
    min-width:0 !important;
    box-sizing:border-box !important;
  }
  .st-key-index_dashboard [data-testid="stHorizontalBlock"] > [data-testid="column"],
  .st-key-scanner_dashboard [data-testid="stHorizontalBlock"] > [data-testid="column"],
  .st-key-universe_summary [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    display:block !important;
    width:100% !important;
    max-width:100% !important;
    min-width:0 !important;
    flex:none !important;
    box-sizing:border-box !important;
  }
  .st-key-index_dashboard [data-testid="stVerticalBlock"],
  .st-key-scanner_dashboard [data-testid="stVerticalBlock"],
  .st-key-universe_summary [data-testid="stVerticalBlock"],
  .st-key-index_dashboard [data-testid="stElementContainer"],
  .st-key-scanner_dashboard [data-testid="stElementContainer"],
  .st-key-universe_summary [data-testid="stElementContainer"] {
    min-width:0 !important;
    max-width:100% !important;
    box-sizing:border-box !important;
  }
  .st-key-scanner_dashboard h3 {
    font-size:clamp(.82rem,2.8vw,1.05rem) !important;
    line-height:1.2 !important;
    overflow-wrap:anywhere !important;
  }
  .st-key-scanner_dashboard [data-testid="stMetricValue"] {
    font-size:clamp(1.05rem,3.6vw,1.45rem) !important;
  }
  .st-key-scanner_dashboard [data-testid="stButton"],
  .st-key-scanner_dashboard [data-testid="stButton"] button {
    width:100% !important;
    min-width:0 !important;
    box-sizing:border-box !important;
    white-space:normal !important;
    overflow-wrap:anywhere !important;
    padding:.4rem .2rem !important;
    font-size:clamp(.65rem,2.3vw,.78rem) !important;
  }
}
</style>
""", unsafe_allow_html=True)

with st.container(key="scanner_dashboard"):
    st.subheader("🧭 Scanner Dashboard")
    st.caption("✨ All eight scanners at a glance · Tap any card to view its stock table.")
    card_items = list(sections.items())
    for row_start in range(0, len(card_items), 2):
        cols = st.columns(2, gap="small")
        for col, (key, (label, description, data)) in zip(cols, card_items[row_start:row_start + 2]):
            with col:
                with st.container(border=True):
                    st.markdown(f"### {label}")
                    st.caption(description)
                    st.metric("🔎 Stocks found", len(data))
                    if st.button("📋 View stock table →", key=f"open_{key}", use_container_width=True):
                        st.session_state.active_section = key
                        st.rerun()

active_key = st.session_state.get("active_section")
if active_key in sections:
    active_label, active_description, active_data = sections[active_key]
    st.divider()
    if st.button("← Back to dashboard", key="back_to_dashboard"):
        st.session_state.active_section = None
        st.rerun()
    st.header(active_label)
    st.caption(active_description)
    if active_key in {"orb_upper", "orb_lower", "pdh_wick", "pdl_wick"}:
        if not market_open:
            st.info("Wick-at-level signals are available during market hours. ORB signals start after the 09:15–09:30 opening range completes.")
        st.caption(f"Latest completed 5-minute candle. Body ≥20% of range; wick ≥2× body and ≥40% of range. Candle extreme must be within {pdh_pdl_distance:.1f}% of its reference level.")
    elif active_key in {"pdh", "pdl"}:
        st.caption(f"LTP is within {pdh_pdl_distance:.1f}% of the previous completed session level.")
    elif active_key == "losers":
        st.caption("Liquidity-qualified monthly losers, ranked by monthly percentage change.")
    elif active_key == "gainers":
        st.caption("Liquidity-qualified monthly gainers, ranked by monthly percentage change.")
    elif active_key in {"bullish_engulfing", "bearish_engulfing"}:
        st.caption("Latest completed 5-minute candle must engulf the previous completed 5-minute candle's real body. Bullish signals are scanned only in monthly gainers; bearish signals only in monthly losers.")
        if not market_open:
            st.info("Engulfing signals are available during NSE market hours only.")
    render_table(active_label, active_data, f"nifty500_{active_key}")

st.caption(
    "Sources: Nifty Indices constituent CSV and Yahoo Finance | "
    + pd.Timestamp.now(tz="Asia/Kolkata").strftime("App calculation: %d %b %Y, %I:%M:%S %p IST")
)
