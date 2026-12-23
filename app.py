from __future__ import annotations

from io import StringIO
import os
import time

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="TradeMind India | Daily Level Signals", page_icon="📈", layout="wide")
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


@st.cache_data(ttl=900, show_spinner=False)
def download_daily(tickers):
    result = {}
    for start in range(0, len(tickers), 50):
        batch = list(tickers[start:start + 50])
        data = yf.download(batch, period="6mo", interval="1d", group_by="ticker",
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


@st.cache_data(ttl=60, show_spinner=False)
def download_live_minutes(tickers):
    result = {}
    for start in range(0, len(tickers), 40):
        batch = list(tickers[start:start + 40])
        data = yf.download(batch, period="1d", interval="1m", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True, timeout=25,
                           prepost=False)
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


def clean_daily(frame):
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
    return frame.sort_index().dropna(subset=["High", "Low", "Close"])


def live_quote(frame):
    if frame is None or frame.empty:
        return None, None, None
    data = frame.copy()
    data.index = pd.to_datetime(data.index)
    if getattr(data.index, "tz", None) is not None:
        data.index = data.index.tz_convert("Asia/Kolkata").tz_localize(None)
    data = data.sort_index().dropna(subset=["High", "Low", "Close"])
    if data.empty:
        return None, None, None
    return float(data["Close"].iloc[-1]), float(data["High"].max()), float(data["Low"].min())


def last_completed_3m_candle(frame):
    """Resample 1-minute Yahoo bars and return the last fully closed 3-minute candle."""
    if frame is None or frame.empty:
        return None
    data = frame.copy()
    data.index = pd.to_datetime(data.index)
    if getattr(data.index, "tz", None) is not None:
        data.index = data.index.tz_convert("Asia/Kolkata").tz_localize(None)
    data = data.sort_index().dropna(subset=["Open", "High", "Low", "Close"])
    if data.empty:
        return None
    bars = data.resample("3min", origin="start_day", offset="15min", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Open", "High", "Low", "Close"])
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    if not bars.empty and bars.index[-1] + pd.Timedelta(minutes=3) > now:
        bars = bars.iloc[:-1]
    return bars.iloc[-1] if not bars.empty else None


def find_daily_matches(frame, tolerance_pct, min_age_days, max_touches):
    """Find confirmed 7-candle pivots with 3 completed daily candles on each side."""
    if frame is None or frame.empty: return [], []
    data = clean_daily(frame)
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    if not data.empty and data.index[-1].date() >= today: data = data.iloc[:-1]
    if len(data) < 10: return [], []
    tolerance = tolerance_pct / 100.0
    last_date, last_close = pd.Timestamp(data.index[-1]), float(data["Close"].iloc[-1])
    found = {"BUY": [], "SELL": []}
    for i in range(3, len(data) - 3):
        swing_date = pd.Timestamp(data.index[i])
        age = (last_date.date() - swing_date.date()).days
        if age < min_age_days: continue
        left, right, candle = data.iloc[i-3:i], data.iloc[i+1:i+4], data.iloc[i]
        lo, hi = float(candle["Low"]), float(candle["High"])
        low_pivot = lo < float(left["Low"].min()) and lo < float(right["Low"].min())
        high_pivot = hi > float(left["High"].max()) and hi > float(right["High"].max())
        for side, pivot, level, col in (("BUY", low_pivot, lo, "Low"), ("SELL", high_pivot, hi, "High")):
            if not pivot or level <= 0: continue
            touches, in_touch = 0, False
            for _, bar in data.iloc[i+4:].iterrows():
                touched = float(bar["Low"]) <= level*(1+tolerance) and float(bar["High"]) >= level*(1-tolerance)
                if touched and not in_touch: touches += 1
                in_touch = touched
            if touches <= max_touches:
                found[side].append({"Swing date": swing_date.strftime("%d-%b-%Y"), "Swing age (days)": age, "Swing " + col.lower(): round(level, 2), "Touches since confirmation": touches, "Distance from close %": round(abs(last_close-level)/level*100, 2), "Level": level})
    for side in found:
        found[side].sort(key=lambda x: (x["Touches since confirmation"], x["Distance from close %"], -x["Swing age (days)"]))
    return found["BUY"], found["SELL"]

def make_live_signal(trade_side, candle, level, ltp, stock, company, level_date, proximity_pct):
    """Signal only from a completed 3-minute rejection candle at a nearby daily swing."""
    if candle is None or level is None or ltp is None:
        return None
    o, h, low, close = (float(candle[k]) for k in ("Open", "High", "Low", "Close"))
    rng = h - low
    if rng <= 0:
        return None
    lower_wick, upper_wick = min(o, close) - low, h - max(o, close)
    body = abs(close - o)
    # Rejection wick must be at least the body and at least 40% of the candle range.
    if trade_side == "BUY":
        near = abs(ltp - level) / level <= proximity_pct / 100.0
        rejected = low <= level * 1.003 and close > level and lower_wick >= max(body, rng * 0.40)
        sl = min(low, level * 0.997)
        if not (near and rejected and close > o and close > sl):
            return None
        entry, target = close, close + 2 * (close - sl)
    else:
        near = abs(ltp - level) / level <= 0.003
        rejected = h >= level * 0.997 and close < level and upper_wick >= max(body, rng * 0.40)
        sl = max(h, level * 1.003)
        if not (near and rejected and close < o and close < sl):
            return None
        entry, target = close, close - 2 * (sl - close)
    return {
        "Stock": stock, "Company": company, "Setup": "3-min wick reversal",
        "Level": round(level, 2), "Swing date": level_date,
        "LTP": round(ltp, 2), "3-min close / entry ref": round(entry, 2),
        "Stop-loss": round(sl, 2), "Target / exit (1:2)": round(target, 2),
        "Status": "LIVE " + trade_side,
    }

# Auto-refresh during NSE hours. Quote feed itself may be delayed.
now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
market_open = now_ist.weekday() < 5 and (now_ist.hour, now_ist.minute) >= (9, 15) and (now_ist.hour, now_ist.minute) <= (15, 30)
if now_ist.weekday() < 5:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=60_000 if market_open else 300_000, limit=None, key="daily_level_live_refresh")

st.title("📊 TradeMind India | Daily Swing Support & Resistance")
st.caption("Two daily-level data lists + two live signal lists · Nifty 500 · confirmed 7-candle daily swing highs/lows")

with st.sidebar:
    st.header("Scanner settings")
    top_n = st.slider("Highest-liquidity stocks to scan", 25, 200, 100, 25)
    min_value = st.number_input("Minimum 20-day average traded value (₹ crore)", 0.0, 10000.0, 10.0, 1.0)
    tolerance = st.select_slider("LTP proximity to daily swing level", options=[0.1, 0.2, 0.3, 0.5], value=0.3, format_func=lambda x: f"{x:.1f}%")
    min_age = st.selectbox("Minimum age of confirmed swing", [7, 10, 14, 21], index=0, format_func=lambda x: f"{x} calendar days")
    max_touches = st.selectbox("Maximum retest episodes after swing confirmation", [0, 1, 2], index=2)
    refresh = st.button("Refresh all data", use_container_width=True)
    st.caption("A swing is a strict pivot versus 3 completed daily candles on each side. Consecutive retest days count as one touch.")

if refresh:
    load_universe.clear()
    download_daily.clear()
    download_live_minutes.clear()
    st.rerun()

try:
    with st.spinner("Loading Nifty 500 and ranking stocks by liquidity…"):
        universe = load_universe()
        daily_data = download_daily(tuple(universe["Ticker"]))
        ranked = []
        for stock, company, ticker in universe.itertuples(index=False, name=None):
            frame = daily_data.get(ticker)
            if frame is None or frame.empty or "Volume" not in frame:
                continue
            d = clean_daily(frame).tail(20)
            avg_value = float((d["Close"].astype(float) * d["Volume"].astype(float)).mean())
            if avg_value >= min_value * 1e7:
                ranked.append({"Stock": stock, "Company": company, "Ticker": ticker, "Avg value ₹Cr": avg_value / 1e7})
        liquid = pd.DataFrame(ranked)
        if liquid.empty:
            st.warning("No stocks passed the liquidity filter. Lower the minimum traded-value setting.")
            st.stop()
        liquid = liquid.sort_values("Avg value ₹Cr", ascending=False).head(top_n)

    data_buy, data_sell, meta = [], [], {}
    for row in liquid.itertuples(index=False):
        buy_matches, sell_matches = find_daily_matches(daily_data.get(row.Ticker), 0.2, min_age, max_touches)
        for match in buy_matches:
            meta.setdefault((row.Ticker, "BUY"), []).append(match)
        for match in sell_matches:
            meta.setdefault((row.Ticker, "SELL"), []).append(match)

    matched_tickers = tuple(sorted({ticker for ticker, side in meta}))
    with st.spinner("Checking LTP proximity and completed 3-minute candles…"):
        live_data = download_live_minutes(matched_tickers) if market_open and matched_tickers else {}

    live_buy, live_sell = [], []
    for row in liquid.itertuples(index=False):
        quote, day_high, day_low = live_quote(live_data.get(row.Ticker))
        if quote is None:
            continue
        candle = last_completed_3m_candle(live_data.get(row.Ticker))
        support_candidates = meta.get((row.Ticker, "BUY"), [])
        resistance_candidates = meta.get((row.Ticker, "SELL"), [])
        support_match = min(support_candidates, key=lambda x: abs(quote-x["Level"])/x["Level"]) if support_candidates else None
        resistance_match = min(resistance_candidates, key=lambda x: abs(quote-x["Level"])/x["Level"]) if resistance_candidates else None
        # Level watchlists show only historical confirmed swings currently within the LTP proximity band.
        if support_match and abs(quote - support_match["Level"]) / support_match["Level"] <= tolerance / 100:
            data_buy.append({"Stock": row.Stock, "Company": row.Company, **{k: v for k, v in support_match.items() if k != "Level"}, "LTP": round(quote, 2), "Distance from LTP %": round(abs(quote-support_match["Level"])/support_match["Level"]*100, 2), "20D avg value ₹Cr": round(row[3], 1)})
            signal = make_live_signal("BUY", candle, support_match["Level"], quote, row.Stock, row.Company, support_match["Swing date"], tolerance)
            if signal: live_buy.append(signal)
        if resistance_match and abs(quote - resistance_match["Level"]) / resistance_match["Level"] <= tolerance / 100:
            data_sell.append({"Stock": row.Stock, "Company": row.Company, **{k: v for k, v in resistance_match.items() if k != "Level"}, "LTP": round(quote, 2), "Distance from LTP %": round(abs(quote-resistance_match["Level"])/resistance_match["Level"]*100, 2), "20D avg value ₹Cr": round(row[3], 1)})
            signal = make_live_signal("SELL", candle, resistance_match["Level"], quote, row.Stock, row.Company, resistance_match["Swing date"], tolerance)
            if signal: live_sell.append(signal)

except Exception as error:
    st.error(f"Unable to build the lists: {error}")
    st.info("Yahoo Finance is an unofficial data feed and intraday quotes can be delayed or incomplete. Verify prices with your broker.")
    st.stop()

def sort_table(rows):
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["Touches since confirmation", "Distance from close %", "Stock"]) if "Touches since confirmation" in frame else frame.sort_values(["Setup", "Stock"])
    return frame

data_buy_df, data_sell_df = sort_table(data_buy), sort_table(data_sell)
live_buy_df, live_sell_df = sort_table(live_buy), sort_table(live_sell)

st.markdown("""
<style>
@keyframes live-flash { 0%,100% {background:#6b1515;color:#fff;} 50% {background:#ff3030;color:#fff;} }
.live-flash {animation:live-flash 0.9s infinite; padding:7px 12px; border-radius:7px; font-weight:800; display:inline-block; margin:4px 0 10px 0;}
</style>
""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Liquid stocks scanned", len(liquid))
m2.metric("BUY level matches", len(data_buy_df))
m3.metric("SELL level matches", len(data_sell_df))
m4.metric("Live signals", len(live_buy_df) + len(live_sell_df))

st.header("SET 1 — DAILY LEVEL DATA")
left, right = st.columns(2)
with left:
    st.subheader("🟢 BUY DATA — LTP near confirmed swing support")
    st.caption("Historical confirmed 7-candle swing lows where current LTP is within the selected proximity band.")
    st.dataframe(data_buy_df.drop(columns=["Level"], errors="ignore"), use_container_width=True, hide_index=True)
with right:
    st.subheader("🔴 SELL DATA — LTP near confirmed swing resistance")
    st.caption("Historical confirmed 7-candle swing highs where current LTP is within the selected proximity band.")
    st.dataframe(data_sell_df.drop(columns=["Level"], errors="ignore"), use_container_width=True, hide_index=True)

st.divider()
st.header("SET 2 — LIVE SIGNALS")
st.caption("Live signal tables only populate during market hours when intraday quotes are available. A blinking alert means the current price meets the defined rule; it is not an order.")
left, right = st.columns(2)
with left:
    st.subheader("🟢 BUY LIVE — 3-minute bullish wick reversal at support")
    if not live_buy_df.empty:
        st.markdown('<span class="live-flash">🟢 LIVE BUY SIGNAL</span>', unsafe_allow_html=True)
        for item in live_buy:
            st.markdown(f'<span class="live-flash">{item["Stock"]} · LTP ₹{item["LTP"]:.2f} · {item["Setup"]}</span>', unsafe_allow_html=True)
    st.dataframe(live_buy_df, use_container_width=True, hide_index=True)
with right:
    st.subheader("🔴 SELL LIVE — 3-minute bearish wick reversal at resistance")
    if not live_sell_df.empty:
        st.markdown('<span class="live-flash">🔴 LIVE SELL SIGNAL</span>', unsafe_allow_html=True)
        for item in live_sell:
            st.markdown(f'<span class="live-flash">{item["Stock"]} · LTP ₹{item["LTP"]:.2f} · {item["Setup"]}</span>', unsafe_allow_html=True)
    st.dataframe(live_sell_df, use_container_width=True, hide_index=True)

st.divider()
st.markdown(f"""
**Daily swing rules**
- Nifty 500, ranked by 20-day average traded value; default top 100 and minimum ₹10 crore.
- BUY DATA: historical confirmed **7-candle daily swing lows** only when current LTP is within **{tolerance:.1f}%** of support.
- SELL DATA: historical confirmed **7-candle daily swing highs** only when current LTP is within **{tolerance:.1f}%** of resistance.
- A swing is included only after its 3 right-side candles close; today's unfinished daily candle is ignored.
- Minimum swing age: **{min_age} calendar days**. Retest-count tolerance: **0.2%**.
- Maximum distinct retest episodes after confirmation: **{max_touches}**.
 
**3-minute reversal signal rules**
- The scanner checks only the last fully completed 3-minute candle when LTP is within the selected proximity band.
- BUY: bullish candle, lower wick at least 40% of candle range and at least the body, with close above confirmed support.
- SELL: bearish candle, upper wick at least 40% of candle range and at least the body, with close below confirmed resistance.
- Entry reference is the completed 3-minute candle close. Stop-loss is beyond that candle's wick with a 0.3% level buffer; target reference is 2R.
- No breakout signals are generated.
""")
st.warning("Important data limitation: Yahoo Finance intraday prices are unofficial, may be delayed/incomplete and are not guaranteed real-time. The live signal uses the latest available 1-minute quote, not exchange-certified ticks. Verify with your broker. A level match or signal does not guarantee a reversal or breakout.")
st.caption("Screening and educational use only. No broker orders are placed.")
