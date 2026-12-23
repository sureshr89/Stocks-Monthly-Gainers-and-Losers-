from __future__ import annotations

from io import StringIO
from html import escape
from zoneinfo import ZoneInfo
from datetime import datetime
import os
import time

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India | Nifty 500 Monthly Gainers & Losers", page_icon="📈", layout="wide")
NIFTY500_URL = os.getenv("NIFTY500_CSV_URL", "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv")
TARGET_DATA_DATE = "2026-12-22"  # Fixed reporting session.
INDEXES = [
    ("Nifty 50", "^NSEI"),
    ("Bank Nifty", "^NSEBANK"),
    ("Nifty Financial Services", "^CNXFIN"),
    ("Nifty Midcap 100", "^CNXMDCP100"),
    ("Nifty Smallcap 100", "^CNXSC"),
    ("Nifty IT", "^CNXIT"),
    ("Nifty Auto", "^CNXAUTO"),
    ("Nifty Pharma", "^CNXPHARMA"),
    ("Nifty FMCG", "^CNXFMCG"),
    ("Nifty Metal", "^CNXMETAL"),
]


@st.cache_data(ttl=300, show_spinner=False)
def load_index_snapshot():
    rows = []
    target_date = datetime.strptime(TARGET_DATA_DATE, "%Y-%m-%d").date()
    for name, ticker in INDEXES:
        try:
            daily = yf.download(ticker, start=TARGET_DATA_DATE, end=(pd.Timestamp(TARGET_DATA_DATE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), interval="1d", auto_adjust=False, progress=False, threads=False)
            if daily is None or daily.empty:
                rows.append({"Index": name, "Status": "DATA UNAVAILABLE"})
                continue
            if isinstance(daily.columns, pd.MultiIndex):
                for level in range(daily.columns.nlevels):
                    if ticker in daily.columns.get_level_values(level):
                        daily = daily.xs(ticker, axis=1, level=level, drop_level=True)
                        break
                if isinstance(daily.columns, pd.MultiIndex):
                    daily.columns = daily.columns.get_level_values(-1)
            daily = daily.dropna(subset=["Close", "Open"]).sort_index()
            idx = pd.to_datetime(daily.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
            daily.index = idx
            target_rows = daily.loc[[d == target_date for d in daily.index.date]]
            if target_rows.empty:
                latest_available = daily.index[-1].date().isoformat() if not daily.empty else "none"
                rows.append({"Index": name, "Status": f"TARGET DATE UNAVAILABLE (latest {latest_available})"})
                continue
            latest = target_rows.iloc[-1]
            session_date = target_rows.index[-1].date()
            prior_rows = daily.loc[daily.index.date < session_date]
            if prior_rows.empty:
                rows.append({"Index": name, "Status": "PREVIOUS CLOSE UNAVAILABLE"})
                continue
            prev_close = float(prior_rows.iloc[-1]["Close"])
            price = float(latest["Close"])
            day_open = float(latest["Open"])
            if min(price, day_open, prev_close) <= 0:
                rows.append({"Index": name, "Status": "INVALID PRICE"})
                continue
            day_change = (price / prev_close - 1) * 100
            vs_open = (price / day_open - 1) * 100
            if price > day_open and price > prev_close:
                direction = "BULLISH"
            elif price < day_open and price < prev_close:
                direction = "BEARISH"
            else:
                direction = "NEUTRAL"
            rows.append({
                "Index": name, "LTP": price, "Day change %": day_change,
                "Vs Open %": vs_open, "Direction": direction,
                "Status": "TARGET DATE VERIFIED", "Timestamp": session_date.isoformat(),
            })
        except Exception as error:
            rows.append({"Index": name, "Status": f"DATA ERROR: {type(error).__name__}"})
    return rows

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
        data = yf.download(batch, period="3mo", interval="1d", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=25)
        if data is not None and not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                # yfinance may return (Ticker, Price) or (Price, Ticker).
                for ticker in batch:
                    extracted = None
                    for level in range(data.columns.nlevels):
                        if ticker in data.columns.get_level_values(level):
                            try:
                                extracted = data.xs(ticker, axis=1, level=level, drop_level=True)
                                break
                            except (KeyError, ValueError):
                                pass
                    if extracted is not None and not extracted.empty:
                        if isinstance(extracted.columns, pd.MultiIndex):
                            extracted.columns = extracted.columns.get_level_values(-1)
                        result[ticker] = extracted.dropna(how="all")
            elif len(batch) == 1:
                result[batch[0]] = data.dropna(how="all")

        # Yahoo's broad period response can lag the latest completed session.
        # Request the target session explicitly for tickers missing that candle.
        target_day = pd.Timestamp(TARGET_DATA_DATE).date()
        missing = []
        for ticker in batch:
            existing = result.get(ticker)
            has_target = (
                existing is not None and not existing.empty
                and any(pd.Timestamp(i).date() == target_day for i in existing.index)
            )
            if not has_target:
                missing.append(ticker)
        if missing:
            exact = yf.download(
                missing, start=TARGET_DATA_DATE, end=(pd.Timestamp(TARGET_DATA_DATE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                interval="1d", group_by="ticker", auto_adjust=False,
                progress=False, threads=True, timeout=25
            )
            if exact is not None and not exact.empty:
                for ticker in missing:
                    candle = None
                    if isinstance(exact.columns, pd.MultiIndex):
                        for level in range(exact.columns.nlevels):
                            if ticker in exact.columns.get_level_values(level):
                                try:
                                    candle = exact.xs(ticker, axis=1, level=level, drop_level=True)
                                    break
                                except (KeyError, ValueError):
                                    pass
                    elif len(missing) == 1:
                        candle = exact
                    if candle is not None and not candle.empty:
                        candle = candle.dropna(how="all")
                        if not candle.empty:
                            prior = result.get(ticker)
                            result[ticker] = pd.concat([prior, candle]) if prior is not None else candle
                            result[ticker] = result[ticker][~result[ticker].index.duplicated(keep="last")].sort_index()
        time.sleep(0.1)
    return result


st.title("📈 TradeMind India | Nifty 500 Monthly Gainers & Losers")
st.caption("Monthly change compares the latest available close with the last trading-day close on or before one calendar month earlier. Each monthly list is split by whether the latest price is above or below today's Open.")

@st.fragment(run_every="30s")
def render_live_market_dashboard():
    st.subheader(f"🇮🇳 Yahoo Finance market direction | 10 key indices | {TARGET_DATA_DATE}")
    st.caption(f"Historical session: {TARGET_DATA_DATE}. Bullish = close above that session's Open and previous close; Bearish = below both; otherwise Neutral.")
    with st.spinner("Checking index prices…"):
        index_rows = load_index_snapshot()
    
    valid_directions = [row["Direction"] for row in index_rows if row.get("Status") == "TARGET DATE VERIFIED" and row.get("Direction") in ("BULLISH", "BEARISH", "NEUTRAL")]
    bull_count = valid_directions.count("BULLISH")
    bear_count = valid_directions.count("BEARISH")
    neutral_count = valid_directions.count("NEUTRAL")
    if len(valid_directions) >= 7 and bull_count >= 6:
        overall = "BULLISH"
    elif len(valid_directions) >= 7 and bear_count >= 6:
        overall = "BEARISH"
    else:
        overall = "MIXED / WAIT"
    if valid_directions:
        st.metric("Overall market bias", overall, f"{bull_count} bullish · {bear_count} bearish · {neutral_count} neutral")
    else:
        st.info("Live index readings are unavailable or the market is closed. No current directional signal is being shown.")
    
    table_rows = []
    for row in index_rows:
        if row.get("Status") == "TARGET DATE VERIFIED":
            table_rows.append(
                f"<tr><td>{escape(row['Index'])}</td><td>{row['LTP']:,.2f}</td>"
                f"<td>{row['Day change %']:+.2f}%</td><td>{row['Vs Open %']:+.2f}%</td>"
                f"<td><span class='signal {row['Direction'].lower()}'>{row['Direction']}</span></td>"
                f"<td>{escape(row['Timestamp'])}</td></tr>"
            )
        else:
            table_rows.append(
                f"<tr><td>{escape(row['Index'])}</td><td colspan='4'>—</td>"
                f"<td>{escape(row['Status'])}</td></tr>"
            )
    st.markdown("""
    <style>
    @keyframes pulse-signal { 0%,100% { opacity:1; } 50% { opacity:.28; } }
    .market-table { width:100%; border-collapse:collapse; font-size:14px; }
    .market-table th,.market-table td { padding:9px 7px; border-bottom:1px solid rgba(128,128,128,.25); text-align:left; }
    .market-table th { font-weight:700; }
    .signal { font-weight:800; }
    .signal.bullish { color:#00b386; animation:pulse-signal 1.2s infinite; }
    .signal.bearish { color:#ff5c5c; animation:pulse-signal 1.2s infinite; }
    .signal.neutral { color:#d6a642; }
    </style>
    <table class="market-table">
    <thead><tr><th>Index</th><th>LTP</th><th>Day %</th><th>Vs Open %</th><th>Signal</th><th>Updated</th></tr></thead>
    <tbody>
    """ + "".join(table_rows) + """
    </tbody></table>
    """, unsafe_allow_html=True)
    st.caption("Yahoo Finance is unofficial and may delay or throttle quotes. These are historical daily-session readings for the requested date, not live quotes.")
    if st.button("Refresh market direction", use_container_width=False):
        load_index_snapshot.clear()
        st.rerun()
    

render_live_market_dashboard()

with st.sidebar:
    st.header("Scanner settings")
    min_value = st.number_input("Minimum 20-day average traded value (₹ crore)", min_value=0.0, max_value=10000.0, value=10.0, step=1.0)
    show_n = st.selectbox("Maximum stocks in each table", [10, 20, 30, 50, 100, 500], index=3)
    refresh = st.button("Refresh stock lists", use_container_width=True)
    st.caption("Liquidity filter uses average daily traded value (Close × Volume) over the latest 20 available sessions.")

if refresh:
    load_universe.clear()
    download_daily.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 stocks and calculating monthly performance, today's Open and liquidity…"):
        universe = load_universe()
        daily = download_daily(tuple(universe["Ticker"]))
        records = []
        for stock, company, ticker in universe.itertuples(index=False, name=None):
            frame = daily.get(ticker)
            if frame is None or frame.empty:
                continue
            frame = frame.copy().dropna(subset=["Close", "Volume"]).sort_index()
            if len(frame) < 2 or "Open" not in frame.columns:
                continue

            # Use the explicitly requested session; never silently fall back to an older candle.
            target_date = datetime.strptime(TARGET_DATA_DATE, "%Y-%m-%d").date()
            target_mask = [pd.Timestamp(idx).date() == target_date for idx in frame.index]
            target_rows = frame.loc[target_mask]
            if target_rows.empty:
                continue
            latest = target_rows.iloc[-1]
            latest_date = pd.Timestamp(target_rows.index[-1])
            prior_rows = frame.loc[frame.index < target_rows.index[-1]]
            if prior_rows.empty:
                continue
            previous_session = prior_rows.iloc[-1]
            previous_close = float(previous_session["Close"])
            reference_cutoff = latest_date - pd.DateOffset(months=1)
            reference_rows = frame.loc[frame.index <= reference_cutoff]
            if reference_rows.empty:
                continue

            reference = reference_rows.iloc[-1]
            latest_price = float(latest["Close"])
            today_open = float(latest["Open"])
            today_high = float(latest["High"])
            today_low = float(latest["Low"])
            reference_close = float(reference["Close"])
            volume = float(latest["Volume"])
            if latest_price <= 0 or today_open <= 0 or reference_close <= 0:
                continue

            # Exclude sessions after the requested historical date from the liquidity average.
            recent = frame.loc[frame.index <= target_rows.index[-1]].tail(20)
            avg_value = float((recent["Close"].astype(float) * recent["Volume"].astype(float)).mean())
            if avg_value < min_value * 1e7:
                continue

            monthly_change_pct = (latest_price / reference_close - 1) * 100
            open_change_pct = (latest_price / today_open - 1) * 100
            records.append({
                "Data date": latest_date.date().isoformat(),
                "Stock": stock,
                "Company": company,
                "Previous close ₹": round(previous_close, 2),
                "Latest price ₹": round(latest_price, 2),
                "Today's Open ₹": round(today_open, 2),
                "Today's High ₹": round(today_high, 2),
                "Today's Low ₹": round(today_low, 2),
                "Price basis": f"Yahoo Finance daily candle for {TARGET_DATA_DATE}",
                "Vs Open %": round(open_change_pct, 2),
                "1M reference date": pd.Timestamp(reference.name).date().isoformat(),
                "1M reference close ₹": round(reference_close, 2),
                "1M change %": round(monthly_change_pct, 2),
                "Traded value today ₹Cr": round(latest_price * volume / 1e7, 2),
                "20D avg traded value ₹Cr": round(avg_value / 1e7, 2),
            })

    market = pd.DataFrame(records)
    if market.empty:
        st.warning("No Nifty 500 stocks passed the data and liquidity filters. Try lowering the minimum traded value or refresh later.")
        st.stop()

    monthly_gainers = market[market["1M change %"] > 0]
    monthly_losers = market[market["1M change %"] < 0]

    gainers_above = monthly_gainers[monthly_gainers["Latest price ₹"] > monthly_gainers["Today's Open ₹"]].sort_values(
        ["1M change %", "20D avg traded value ₹Cr"], ascending=[False, False]
    ).head(show_n).reset_index(drop=True)
    gainers_below = monthly_gainers[monthly_gainers["Latest price ₹"] < monthly_gainers["Today's Open ₹"]].sort_values(
        ["1M change %", "20D avg traded value ₹Cr"], ascending=[False, False]
    ).head(show_n).reset_index(drop=True)
    losers_above = monthly_losers[monthly_losers["Latest price ₹"] > monthly_losers["Today's Open ₹"]].sort_values(
        ["1M change %", "20D avg traded value ₹Cr"], ascending=[True, False]
    ).head(show_n).reset_index(drop=True)
    losers_below = monthly_losers[monthly_losers["Latest price ₹"] < monthly_losers["Today's Open ₹"]].sort_values(
        ["1M change %", "20D avg traded value ₹Cr"], ascending=[True, False]
    ).head(show_n).reset_index(drop=True)

    a, b, c = st.columns(3)
    a.metric("Nifty 500 stocks with data", len(market))
    b.metric("Monthly gainers", len(monthly_gainers))
    c.metric("Monthly losers", len(monthly_losers))

    st.subheader("🟢 MONTHLY GAINERS")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**1. LTP ABOVE TODAY'S OPEN**")
        st.caption("Monthly gainers currently trading above today's opening price.")
        st.dataframe(gainers_above, use_container_width=True, hide_index=True)
    with col2:
        st.markdown("**2. LTP BELOW TODAY'S OPEN**")
        st.caption("Monthly gainers currently trading below today's opening price.")
        st.dataframe(gainers_below, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🔴 MONTHLY LOSERS")
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**3. LTP ABOVE TODAY'S OPEN**")
        st.caption("Monthly losers currently trading above today's opening price.")
        st.dataframe(losers_above, use_container_width=True, hide_index=True)
    with col4:
        st.markdown("**4. LTP BELOW TODAY'S OPEN**")
        st.caption("Monthly losers currently trading below today's opening price.")
        st.dataframe(losers_below, use_container_width=True, hide_index=True)

    latest_dates = [pd.Timestamp(frame.index[-1]).date().isoformat() for frame in daily.values() if frame is not None and not frame.empty]
    last_data_date = max(latest_dates) if latest_dates else "Unavailable"
    st.caption(f"Requested data date: {TARGET_DATA_DATE} · Rows shown: {len(market)} · Yahoo Finance daily data refreshes every 5 minutes.")
    if market["Data date"].nunique() != 1 or market["Data date"].iloc[0] != TARGET_DATA_DATE:
        st.error("Date validation failed: the table contains a session other than the requested date.")
    st.info(f"Date lock: all displayed stock rows are restricted to {TARGET_DATA_DATE}. Stocks without a Yahoo Finance candle for that exact date are omitted; the app will not substitute 20-Dec or another older session. Open, High, Low and Close come from that same daily candle.")

except Exception as error:
    st.error(f"Unable to load the Nifty 500 lists: {error}")
    st.info("The constituent list or Yahoo Finance data may be temporarily unavailable. Use Refresh stock lists and try again.")

st.warning("Data note: Yahoo Finance is an unofficial market-data source. Prices and volumes may be delayed, incomplete, or unavailable. Verify market data with your broker before making decisions.")
st.caption("This page displays monthly market performance and price position versus today's Open only. It does not generate BUY/SELL signals or place orders.")
