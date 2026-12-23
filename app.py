from __future__ import annotations

from io import StringIO

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Nifty 500 52-Week High Low", page_icon="📊", layout="wide")

UNIVERSE_URLS = [
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/csv,text/plain,*/*",
    "Referer": "https://www.niftyindices.com/",
}


@st.cache_data(ttl=3600, show_spinner=False)
def load_universe() -> pd.DataFrame:
    errors = []
    for url in UNIVERSE_URLS:
        try:
            response = requests.get(url, headers=HEADERS, timeout=20)
            response.raise_for_status()
            source = pd.read_csv(StringIO(response.text))
            columns = {str(c).strip().lower(): c for c in source.columns}
            symbol_col = columns.get("symbol")
            company_col = columns.get("company name") or columns.get("companyname")
            if not symbol_col:
                raise ValueError("Nifty 500 CSV has no Symbol column")
            stocks = pd.DataFrame({
                "Stock": source[symbol_col].astype(str).str.strip().str.upper(),
                "Company": source[company_col].astype(str).str.strip() if company_col else source[symbol_col].astype(str),
            })
            stocks = stocks[stocks["Stock"].str.fullmatch(r"[A-Z0-9&-]+", na=False)].drop_duplicates("Stock")
            if len(stocks) < 450:
                raise ValueError(f"Only {len(stocks)} constituents found")
            stocks["Ticker"] = stocks["Stock"] + ".NS"
            return stocks.reset_index(drop=True)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    raise RuntimeError("Could not load the Nifty 500 list. " + " | ".join(errors))


@st.cache_data(ttl=900, show_spinner=False)
def load_year_history(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    result = {}
    for start in range(0, len(tickers), 40):
        batch = list(tickers[start:start + 40])
        raw = yf.download(
            batch, period="1y", interval="1d", group_by="ticker",
            auto_adjust=False, actions=False, progress=False, threads=5,
            timeout=30, multi_level_index=True,
        )
        for ticker in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    part = raw.xs(ticker, axis=1, level=-1, drop_level=True)
                elif len(batch) == 1:
                    part = raw.copy()
                else:
                    continue
                part.columns = [str(c).title() for c in part.columns]
                needed = ["Open", "High", "Low", "Close"]
                if not set(needed).issubset(part.columns):
                    continue
                part = part[needed].apply(pd.to_numeric, errors="coerce").dropna()
                if not part.empty:
                    result[ticker] = part.sort_index()
            except (KeyError, ValueError, TypeError):
                continue
    return result


def make_52_week_table(universe: pd.DataFrame, histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for stock, company, ticker in universe.itertuples(index=False, name=None):
        frame = histories.get(ticker)
        if frame is None or len(frame) < 2:
            continue
        # Establish levels from the prior 252 sessions, excluding today's candle.
        # This prevents today's wick from creating the very level it supposedly reverses from.
        prior = frame.iloc[:-1].tail(252)
        if prior.empty:
            continue
        day = frame.iloc[-1]
        ltp = float(day["Close"])
        opn, high, low, close = (float(day[k]) for k in ["Open", "High", "Low", "Close"])
        high_52 = float(prior["High"].max())
        low_52 = float(prior["Low"].min())
        body = abs(close - opn)
        upper_wick = max(0.0, high - max(opn, close))
        lower_wick = max(0.0, min(opn, close) - low)
        body_floor = max(body, ltp * 0.001)

        # Only signal when price actually tests/pierces the prior 52-week level
        # and the candle closes back on the safe side: a genuine rejection.
        buy_reversal = low <= low_52 and close > low_52 and lower_wick >= 1.5 * body_floor and lower_wick > upper_wick
        sell_reversal = high >= high_52 and close < high_52 and upper_wick >= 1.5 * body_floor and upper_wick > lower_wick

        if buy_reversal:
            signal = "BUY"
            reason = "Lower wick rejected the prior 52-week low"
        elif sell_reversal:
            signal = "SELL"
            reason = "Upper wick rejected the prior 52-week high"
        else:
            signal = "WAIT"
            reason = "No wick rejection at a prior 52-week level"

        rows.append({
            "Stock": stock,
            "Company": company,
            "LTP ₹": round(ltp, 2),
            "52W High ₹": round(high_52, 2),
            "52W Low ₹": round(low_52, 2),
            "From 52W High %": round((ltp / high_52 - 1) * 100, 2) if high_52 else None,
            "From 52W Low %": round((ltp / low_52 - 1) * 100, 2) if low_52 else None,
            "Today's Upper Wick ₹": round(upper_wick, 2),
            "Today's Lower Wick ₹": round(lower_wick, 2),
            "Wick Signal": signal,
            "Signal Reason": reason,
            "Candle Date": frame.index[-1].date().isoformat(),
        })
    return pd.DataFrame(rows)

st.title("📊 Nifty 500 — 52-Week High / Low")
st.caption("One table only · 52-week range · daily candle wick-based BUY / SELL / WAIT signal")

try:
    with st.spinner("Loading Nifty 500 stocks and one year of daily prices…"):
        universe = load_universe()
        histories = load_year_history(tuple(universe["Ticker"]))
        table = make_52_week_table(universe, histories)

    if table.empty:
        st.warning("No valid Yahoo Finance price data was returned. Please refresh later.")
    else:
        table = table.sort_values(
            ["Wick Signal", "From 52W Low %"],
            ascending=[True, True],
            key=lambda col: col.map({"BUY": 0, "SELL": 1, "WAIT": 2}) if col.name == "Wick Signal" else col,
        )
        st.metric("Stocks with price data", len(table))
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption("52-week levels are calculated from the previous 252 trading sessions, excluding today. BUY appears only when today’s lower wick touches or breaks the prior 52-week low and the candle closes back above it. SELL appears only when today’s upper wick touches or breaks the prior 52-week high and the candle closes back below it. The wick must be at least 1.5× the candle body and larger than the opposite wick. All other stocks show WAIT.")
        st.warning("Signals are rule-based screening indicators, not guaranteed predictions. Yahoo Finance data may be delayed or incomplete. Verify prices and candles with your broker before acting.")
except Exception as exc:
    st.error(f"Unable to load the scanner: {type(exc).__name__}: {exc}")
