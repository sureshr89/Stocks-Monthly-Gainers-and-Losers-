from __future__ import annotations

from datetime import date, timedelta
from io import StringIO
import time

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Nifty 500 Monthly Gainers & Losers", page_icon="📈", layout="wide")

UNIVERSE_URLS = [
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
]
UNIVERSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/csv,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.niftyindices.com/",
}
INDEXES = [
    ("Nifty 50", "^NSEI"), ("Bank Nifty", "^NSEBANK"),
    ("Nifty Financial Services", "^CNXFIN"), ("Nifty Midcap 100", "^CNXMDCP100"),
    ("Nifty Smallcap 100", "^CNXSC"), ("Nifty IT", "^CNXIT"),
    ("Nifty Auto", "^CNXAUTO"), ("Nifty Pharma", "^CNXPHARMA"),
    ("Nifty FMCG", "^CNXFMCG"), ("Nifty Metal", "^CNXMETAL"),
]
PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


def clean_frame(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(-1)
    out.columns = [str(c).title() for c in out.columns]
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    out.index = idx.normalize()
    return out.loc[:, [c for c in PRICE_COLS if c in out.columns]].dropna(how="all").sort_index()


def ticker_frame(data: pd.DataFrame | None, ticker: str, single: bool = False) -> pd.DataFrame:
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        for level in range(data.columns.nlevels):
            if ticker in data.columns.get_level_values(level):
                try:
                    return clean_frame(data.xs(ticker, axis=1, level=level, drop_level=True))
                except (KeyError, ValueError):
                    continue
        return pd.DataFrame()
    return clean_frame(data) if single else pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def latest_session() -> str:
    # Anchor the scanner to Yahoo's latest completed Nifty 50 daily candle.
    hist = yf.Ticker("^NSEI").history(period="10d", interval="1d", auto_adjust=False)
    hist = clean_frame(hist)
    if hist.empty or "Close" not in hist:
        raise RuntimeError("Yahoo Finance did not return a completed Nifty 50 daily candle.")
    return hist.index[-1].date().isoformat()


@st.cache_data(ttl=3600, show_spinner=False)
def load_universe() -> pd.DataFrame:
    failures = []
    for url in UNIVERSE_URLS:
        try:
            response = requests.get(url, headers=UNIVERSE_HEADERS, timeout=20)
            response.raise_for_status()
            source = pd.read_csv(StringIO(response.text))
            columns = {str(c).strip().lower(): c for c in source.columns}
            symbol_col = columns.get("symbol")
            company_col = columns.get("company name") or columns.get("companyname")
            if not symbol_col:
                raise ValueError(f"CSV has no Symbol column; found {list(source.columns)}")
            stocks = pd.DataFrame({
                "Stock": source[symbol_col].astype(str).str.strip().str.upper(),
                "Company": source[company_col].astype(str).str.strip() if company_col else source[symbol_col].astype(str),
            })
            stocks = stocks[
                stocks["Stock"].str.fullmatch(r"[A-Z0-9&-]+", na=False)
                & (stocks["Stock"] != "DUMMYHEG")
            ].drop_duplicates("Stock")
            if len(stocks) < 450:
                raise ValueError(f"Only {len(stocks)} valid constituents; refusing incomplete universe")
            stocks["Ticker"] = stocks["Stock"] + ".NS"
            return stocks.reset_index(drop=True)
        except Exception as exc:
            failures.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not load a complete Nifty 500 constituent list from NSE/Nifty Indices. " + " | ".join(failures))


@st.cache_data(ttl=300, show_spinner=False)
def download_history(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    output: dict[str, pd.DataFrame] = {}
    for offset in range(0, len(tickers), 40):
        batch = list(tickers[offset:offset + 40])
        raw = yf.download(
            batch, period="3mo", interval="1d", group_by="ticker",
            auto_adjust=False, actions=False, progress=False, threads=5,
            timeout=30, multi_level_index=True,
        )
        for ticker in batch:
            part = ticker_frame(raw, ticker, single=(len(batch) == 1))
            if not part.empty:
                output[ticker] = part
        time.sleep(0.15)
    return output


@st.cache_data(ttl=300, show_spinner=False)
def download_indexes() -> dict[str, pd.DataFrame]:
    result = {}
    for name, ticker in INDEXES:
        try:
            hist = clean_frame(yf.Ticker(ticker).history(period="3mo", interval="1d", auto_adjust=False))
            if not hist.empty:
                result[name] = hist
        except Exception:
            result[name] = pd.DataFrame()
    return result


def render_index_table(index_data: dict[str, pd.DataFrame], target: date) -> None:
    rows = []
    for name, _ in INDEXES:
        frame = index_data.get(name, pd.DataFrame())
        if frame.empty or target not in frame.index.date:
            rows.append({"Index": name, "Status": "No Yahoo candle for selected session"})
            continue
        day = frame.loc[frame.index.date == target].iloc[-1]
        prior = frame.loc[frame.index.date < target]
        if prior.empty:
            rows.append({"Index": name, "Status": "Previous close unavailable"})
            continue
        prev_close = float(prior.iloc[-1]["Close"])
        close, opn = float(day["Close"]), float(day["Open"])
        change = (close / prev_close - 1) * 100 if prev_close else float("nan")
        vs_open = (close / opn - 1) * 100 if opn else float("nan")
        signal = "BULLISH" if close > opn and close > prev_close else (
            "BEARISH" if close < opn and close < prev_close else "NEUTRAL"
        )
        rows.append({
            "Index": name, "Open": round(opn, 2), "High": round(float(day["High"]), 2),
            "Low": round(float(day["Low"]), 2), "Close": round(close, 2),
            "Previous close": round(prev_close, 2), "Day change %": round(change, 2),
            "Vs Open %": round(vs_open, 2), "Direction": signal, "Session": target.isoformat(),
            "Status": "Verified",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def build_stock_table(universe: pd.DataFrame, history: dict[str, pd.DataFrame],
                      target: date) -> pd.DataFrame:
    rows = []
    for stock, company, ticker in universe.itertuples(index=False, name=None):
        frame = history.get(ticker)
        if frame is None or frame.empty or not set(PRICE_COLS).issubset(frame.columns):
            continue
        target_rows = frame.loc[frame.index.date == target]
        if target_rows.empty:
            continue
        day = target_rows.iloc[-1]
        # Select only rows with a real Close; Yahoo can include partial rows
        # with a date/index but missing price fields.
        valid_closes = frame.dropna(subset=["Close"]).copy()
        before = valid_closes.loc[valid_closes.index.date < target]
        if before.empty:
            continue
        previous_close = float(before.iloc[-1]["Close"])
        close, opn = float(day["Close"]), float(day["Open"])
        high, low, volume = float(day["High"]), float(day["Low"]), float(day["Volume"])
        numeric_values = [close, opn, high, low, volume, previous_close]
        if not all(pd.notna(value) and value >= 0 for value in numeric_values):
            continue
        if min(close, opn, previous_close) <= 0:
            continue
        month_cutoff = pd.Timestamp(target) - pd.DateOffset(months=1)
        # The reference must be the latest valid Yahoo Close on or before
        # the one-month cutoff, not merely the last indexed row.
        reference_rows = valid_closes.loc[valid_closes.index <= month_cutoff]
        if reference_rows.empty:
            continue
        reference = reference_rows.iloc[-1]
        reference_close = float(reference["Close"])
        if pd.isna(reference_close) or reference_close <= 0:
            continue
        trailing = frame.loc[frame.index.date <= target].tail(20)
        avg_value = float((trailing["Close"].astype(float) * trailing["Volume"].astype(float)).mean())
        rows.append({
            "Session": target.isoformat(), "Stock": stock, "Company": company,
            "Previous close ₹": round(previous_close, 2), "Open ₹": round(opn, 2),
            "High ₹": round(high, 2), "Low ₹": round(low, 2), "Close ₹": round(close, 2),
            "Vs Open %": round((close / opn - 1) * 100, 2),
            "1M reference date": reference.name.date().isoformat(),
            "1M reference close ₹": round(reference_close, 2),
            "1M change %": round((close / reference_close - 1) * 100, 2),
            "Session traded value ₹Cr": round(close * volume / 1e7, 2),
            "20D avg traded value ₹Cr": round(avg_value / 1e7, 2),
        })
    return pd.DataFrame(rows)


st.title("📈 Nifty 500 Monthly Gainers & Losers")
st.caption("Yahoo Finance daily OHLCV · one consistent completed trading session · four monthly performance tables")

with st.sidebar:
    st.header("Scanner settings")
    st.caption("All stocks with a valid Yahoo Finance candle for the selected session are included. No liquidity threshold or row limit is applied.")
    if st.button("Clear all cached data and refresh", use_container_width=True):
        latest_session.clear()
        load_universe.clear()
        download_history.clear()
        download_indexes.clear()
        st.rerun()

try:
    with st.spinner("Finding the latest completed Yahoo Finance session…"):
        session_text = latest_session()
    session_date = date.fromisoformat(session_text)
    st.subheader(f"Market session: {session_text}")
    st.caption("The reporting date is selected automatically from Yahoo Finance's latest completed Nifty 50 daily candle. Stocks without a candle on that exact date are excluded; no older-session substitution is allowed.")

    with st.spinner("Loading Nifty 500 constituents and Yahoo Finance history…"):
        universe = load_universe()
        history = download_history(tuple(universe["Ticker"]))
        index_history = download_indexes()
        market = build_stock_table(universe, history, session_date)

    st.subheader("🇮🇳 Index direction")
    render_index_table(index_history, session_date)

    if market.empty:
        st.warning(f"Yahoo Finance returned no Nifty 500 stocks with a valid {session_text} candle. Try refreshing after Yahoo publishes the daily data.")
        st.stop()

    # Include every stock in the master table; category tables are transparent
    # splits of that complete set, with no liquidity or row-count filter.
    gainers = market[market["1M change %"] > 0]
    losers = market[market["1M change %"] < 0]
    unchanged = market[market["1M change %"] == 0]
    tables = [
        ("🟢 Monthly gainers — Close above session Open", gainers[gainers["Close ₹"] > gainers["Open ₹"]], False),
        ("🟢 Monthly gainers — Close below session Open", gainers[gainers["Close ₹"] < gainers["Open ₹"]], False),
        ("🔴 Monthly losers — Close above session Open", losers[losers["Close ₹"] > losers["Open ₹"]], True),
        ("🔴 Monthly losers — Close below session Open", losers[losers["Close ₹"] < losers["Open ₹"]], True),
    ]
    c1, c2, c3 = st.columns(3)
    c1.metric("Stocks with verified session data", len(market))
    c2.metric("Monthly gainers", len(gainers))
    c3.metric("Monthly losers", len(losers))
    st.metric("Unchanged monthly return", len(unchanged))

    st.subheader("Complete Nifty 500 table — all stocks with verified session data")
    st.dataframe(market.sort_values("1M change %", ascending=False), use_container_width=True, hide_index=True)

    for title, subset, ascending in tables:
        st.subheader(title)
        ordered = subset.sort_values(["1M change %", "20D avg traded value ₹Cr"], ascending=[ascending, False])
        st.dataframe(ordered, use_container_width=True, hide_index=True)

    st.caption(f"Date integrity: every displayed stock row uses {session_text} Open, High, Low, Close and Volume from the same Yahoo daily candle. Previous close is the prior available session. Monthly return uses the last available close on or before one calendar month before the selected session. No liquidity threshold or row limit is applied.")
    st.warning("Yahoo Finance data can be delayed, incomplete or rate-limited. Verify prices with your broker before trading.")
except Exception as exc:
    st.error(f"Unable to refresh the scanner: {type(exc).__name__}: {exc}")
    st.info("Use 'Clear all cached data and refresh' after Yahoo Finance or the Nifty Indices constituent file becomes available.")
