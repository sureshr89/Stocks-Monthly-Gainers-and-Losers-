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


INDEX_TICKERS = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK NIFTY": "^NSEBANK",
    "INDIA VIX": "^INDIAVIX",
}
# International exchange-traded commodity futures available on Yahoo Finance.
# These are COMEX/NYMEX contracts, NOT MCX contracts.
GLOBAL_FUTURES = {
    "COMEX Gold": {"ticker":"GC=F","unit":100.0,"unit_name":"troy oz","currency":"USD"},
    "COMEX Silver": {"ticker":"SI=F","unit":5000.0,"unit_name":"troy oz","currency":"USD"},
    "NYMEX WTI Crude": {"ticker":"CL=F","unit":1000.0,"unit_name":"barrels","currency":"USD"},
    "NYMEX Natural Gas": {"ticker":"NG=F","unit":10000.0,"unit_name":"MMBtu","currency":"USD"},
}

@st.cache_data(ttl=45, show_spinner=False)
def download_global_futures_intraday():
    result = {}
    for label, spec in GLOBAL_FUTURES.items():
        try:
            frame = yf.download(spec["ticker"], period="1d", interval="1m", auto_adjust=False, progress=False, threads=False)
            if frame is not None and not frame.empty:
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(0)
                result[label] = frame.dropna(how="all")
        except Exception:
            continue
    return result

@st.cache_data(ttl=300, show_spinner=False)
def download_global_futures_daily():
    result = {}
    for label, spec in GLOBAL_FUTURES.items():
        try:
            frame = yf.download(spec["ticker"], period="3mo", interval="1d", auto_adjust=False, progress=False, threads=False)
            if frame is not None and not frame.empty:
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(0)
                result[label] = frame.dropna(how="all")
        except Exception:
            continue
    return result

def build_global_futures_signals(daily_data, minute_data, usd_inr=85.0, risk_budget_inr=2000):
    """15m EMA trend + 5m breakout/retest signals for global futures; USD contract risk converted to INR."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    now_naive = now.tz_localize(None)
    rows = []
    for label, spec in GLOBAL_FUTURES.items():
        daily, minute = daily_data.get(label), minute_data.get(label)
        if daily is None or daily.empty or minute is None or minute.empty:
            continue
        frame = minute.copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
        frame = frame.sort_index().dropna(subset=["Open","High","Low","Close"])
        if frame.empty:
            continue
        latest_time = pd.Timestamp(frame.index[-1])
        age = max(0.0, (now_naive-latest_time).total_seconds()/60)
        ltp = float(frame.iloc[-1]["Close"])
        bars5 = frame.resample("5min",origin="start_day",offset="9h30min",label="left",closed="left").agg({"Open":"first","High":"max","Low":"min","Close":"last"})
        bars5 = bars5.loc[(bars5.index+pd.Timedelta(minutes=5))<=now_naive].dropna(subset=["Open","High","Low","Close"])
        bars15 = frame.resample("15min",origin="start_day",offset="9h30min",label="left",closed="left").agg({"Open":"first","High":"max","Low":"min","Close":"last"})
        bars15 = bars15.loc[(bars15.index+pd.Timedelta(minutes=15))<=now_naive].dropna(subset=["Open","High","Low","Close"])
        if len(bars5)<8 or len(bars15)<13:
            continue
        fast=bars15["Close"].ewm(span=5,adjust=False).mean().iloc[-1]
        slow=bars15["Close"].ewm(span=13,adjust=False).mean().iloc[-1]
        last15=float(bars15.iloc[-1]["Close"])
        prior=bars5.iloc[-8:-2]; breakout,retest=bars5.iloc[-2],bars5.iloc[-1]
        level_up=float(prior["High"].max()); level_dn=float(prior["Low"].min())
        tol=max(abs(last15)*0.001,0.0001)
        buy=(fast>slow and last15>fast and float(breakout["Close"])>level_up and float(retest["Low"])<=level_up+tol and float(retest["Close"])>level_up and float(retest["Close"])>float(retest["Open"]))
        sell=(fast<slow and last15<fast and float(breakout["Close"])<level_dn and float(retest["High"])>=level_dn-tol and float(retest["Close"])<level_dn and float(retest["Close"])<float(retest["Open"]))
        if not buy and not sell:
            continue
        side="BUY" if buy else "SELL"
        entry=float(retest["High"])*1.0005 if buy else float(retest["Low"])*0.9995
        stop=float(retest["Low"])*0.9995 if buy else float(retest["High"])*1.0005
        per_unit=abs(entry-stop)
        if per_unit<=0: continue
        target=entry+2*per_unit if buy else entry-2*per_unit
        if buy:
            status="🟢 BUY NOW" if ltp>=entry and ltp<=entry*1.002 and age<=3 else ("⏳ WAIT" if ltp<entry and age<=3 else "⚠️ NO TRADE · STALE/MISSED")
            if ltp<=stop or ltp>=target: status="⚠️ INVALID/MISSED"
        else:
            status="🔴 SELL NOW" if ltp<=entry and ltp>=entry*0.998 and age<=3 else ("⏳ WAIT" if ltp>entry and age<=3 else "⚠️ NO TRADE · STALE/MISSED")
            if ltp>=stop or ltp<=target: status="⚠️ INVALID/MISSED"
        contract_risk_usd=per_unit*float(spec["unit"])
        contract_risk_inr=contract_risk_usd*usd_inr
        contracts=int(risk_budget_inr//contract_risk_inr) if contract_risk_inr>0 else 0
        if contracts < 1:
            status = "⚠️ NO TRADE · 1 CONTRACT EXCEEDS ₹2,000 RISK CAP"
        rows.append({"Instrument":label,"Exchange": "COMEX" if "COMEX" in label else "NYMEX","Yahoo Symbol":spec["ticker"],"Signal":status,"Side":side,"LTP (USD)":round(ltp,4),"Entry (USD)":round(entry,4),"Stop-Loss (USD)":round(stop,4),"Target 2R (USD)":round(target,4),"Contract Unit":f'{spec["unit"]:g} {spec["unit_name"]}',"Risk / Contract (₹)":round(contract_risk_inr,2),"Contracts within ₹2,000 risk":contracts,"Latest Price Time (IST)":latest_time.strftime("%d-%b-%Y %H:%M:%S"),"Price Age (min)":round(age,1)})
    return pd.DataFrame(rows)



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

def build_index_trade_signals(index_history, index_intraday, proximity_pct=0.20):
    """Create spot-index BUY/SELL plans from 15m EMA trend and 5m breakout confirmation."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    now_naive = now.tz_localize(None)
    rows = []
    for label in ("NIFTY 50", "SENSEX", "BANK NIFTY"):
        minute = index_intraday.get(label)
        daily = index_history.get(label)
        if minute is None or minute.empty or daily is None or daily.empty:
            continue
        frame = minute.copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
        frame = frame.sort_index()
        frame = frame.loc[frame.index.date == now.date()].dropna(subset=["Open", "High", "Low", "Close"])
        if frame.empty:
            continue
        latest_time = pd.Timestamp(frame.index[-1])
        age = max(0.0, (now_naive - latest_time).total_seconds() / 60.0)
        ltp = float(frame.iloc[-1]["Close"])
        candles = frame.resample("5min", origin="start_day", offset="9h15min", label="left", closed="left").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        bars5 = candles.loc[(candles.index + pd.Timedelta(minutes=5)) <= now_naive].dropna(subset=["Open", "High", "Low", "Close"])
        bars15 = frame.resample("15min", origin="start_day", offset="9h15min", label="left", closed="left").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        bars15 = bars15.loc[(bars15.index + pd.Timedelta(minutes=15)) <= now_naive].dropna(subset=["Open", "High", "Low", "Close"])
        if len(bars5) < 2 or len(bars15) < 13:
            continue
        fast = bars15["Close"].ewm(span=5, adjust=False).mean().iloc[-1]
        slow = bars15["Close"].ewm(span=13, adjust=False).mean().iloc[-1]
        last15 = float(bars15.iloc[-1]["Close"])
        previous, last = bars5.iloc[-2], bars5.iloc[-1]
        direction = None
        if len(bars5) < 8:
            continue
        prior_range = bars5.iloc[-8:-2]
        breakout_bar, retest_bar = bars5.iloc[-2], bars5.iloc[-1]
        tolerance = max(last15 * 0.001, last15 * 0.0005)
        buy_level, sell_level = float(prior_range["High"].max()), float(prior_range["Low"].min())
        buy_retest = (float(breakout_bar["Close"]) > buy_level and float(retest_bar["Low"]) <= buy_level + tolerance
                      and float(retest_bar["Close"]) > buy_level and float(retest_bar["Close"]) > float(retest_bar["Open"]))
        sell_retest = (float(breakout_bar["Close"]) < sell_level and float(retest_bar["High"]) >= sell_level - tolerance
                       and float(retest_bar["Close"]) < sell_level and float(retest_bar["Close"]) < float(retest_bar["Open"]))
        if fast > slow and last15 > fast and buy_retest:
            direction = "BUY"
            last = retest_bar
            entry = float(last["High"]) * 1.0005
            stop = float(last["Low"]) * 0.9995
        elif fast < slow and last15 < fast and sell_retest:
            direction = "SELL"
            last = retest_bar
            entry = float(last["Low"]) * 0.9995
            stop = float(last["High"]) * 1.0005
        else:
            continue
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        target = entry + 2 * risk if direction == "BUY" else entry - 2 * risk
        if direction == "BUY":
            if ltp <= stop:
                status = "⛔ INVALID · STOP BREACHED"
            elif ltp >= target:
                status = "⚠️ MISSED · TARGET PASSED"
            elif ltp > entry * (1 + proximity_pct / 100):
                status = "⚠️ MISSED · PRICE RAN"
            elif age > 3:
                status = "⚠️ DATA STALE · NO TRADE"
            elif ltp >= entry:
                status = "🟢 BUY NOW"
            else:
                status = "⏳ WAIT"
        else:
            if ltp >= stop:
                status = "⛔ INVALID · STOP BREACHED"
            elif ltp <= target:
                status = "⚠️ MISSED · TARGET PASSED"
            elif ltp < entry * (1 - proximity_pct / 100):
                status = "⚠️ MISSED · PRICE RAN"
            elif age > 3:
                status = "⚠️ DATA STALE · NO TRADE"
            elif ltp <= entry:
                status = "🔴 SELL NOW"
            else:
                status = "⏳ WAIT"
        rows.append({"Index": label, "Signal": status, "LTP": round(ltp, 2),
            "Entry": round(entry, 2), "Stop-Loss": round(stop, 2), "Target (2R)": round(target, 2),
            "Risk Points": round(risk, 2), "Reward Points": round(2 * risk, 2), "RR": "1:2.00",
            "15m Trend": "Bullish" if direction == "BUY" else "Bearish",
            "5m Confirmation (IST)": (bars5.index[-1] + pd.Timedelta(minutes=5)).strftime("%d-%b %H:%M:%S"),
            "Latest Price Time (IST)": latest_time.strftime("%d-%b-%Y %H:%M:%S"),
            "Price Age (min)": round(age, 1)})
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



def build_trade_signals(candidates, daily_data, intraday_data, direction, proximity_pct=0.15):
    """Build conservative daily-level + 15m trend + completed 5m confirmation trade plans."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now.date()
    now_naive = now.tz_localize(None)
    rows = []
    for _, stock in candidates.iterrows():
        ticker = stock["Yahoo Ticker"]
        daily = daily_data.get(ticker)
        minute = intraday_data.get(ticker)
        if daily is None or minute is None or daily.empty or minute.empty:
            continue
        daily = daily.copy()
        daily.index = pd.to_datetime(daily.index)
        if getattr(daily.index, "tz", None) is not None:
            daily.index = daily.index.tz_convert("Asia/Kolkata").tz_localize(None)
        daily = daily.sort_index().dropna(subset=["High", "Low", "Close"])
        daily = daily.loc[daily.index.date < today].tail(60)
        if len(daily) < 20:
            continue

        minute = minute.copy()
        minute.index = pd.to_datetime(minute.index)
        if getattr(minute.index, "tz", None) is not None:
            minute.index = minute.index.tz_convert("Asia/Kolkata").tz_localize(None)
        minute = minute.sort_index().loc[lambda x: x.index.date == today]
        minute = minute.dropna(subset=["Open", "High", "Low", "Close"])
        if minute.empty:
            continue

        def candles_from_minutes(freq):
            candles = minute.resample(
                freq, origin="start_day", offset="9h15min", label="left", closed="left"
            ).agg({"Open":"first", "High":"max", "Low":"min", "Close":"last", "Volume":"sum"})
            return candles.loc[
                (candles.index + pd.Timedelta(freq)) <= now_naive
            ].dropna(subset=["Open", "High", "Low", "Close"])

        bars15 = candles_from_minutes("15min")
        bars5 = candles_from_minutes("5min")
        if len(bars15) < 13 or len(bars5) < 2:
            continue
        ema_fast = bars15["Close"].ewm(span=5, adjust=False).mean()
        ema_slow = bars15["Close"].ewm(span=13, adjust=False).mean()
        last15 = bars15.iloc[-1]
        prev5, last5 = bars5.iloc[-2], bars5.iloc[-1]
        latest_price_time = pd.Timestamp(minute.index[-1])
        ltp = float(minute.iloc[-1]["Close"])
        # Never show an actionable alert from an old Yahoo minute bar.
        price_age_minutes = max(0.0, (now_naive - latest_price_time).total_seconds() / 60.0)
        price_is_fresh = price_age_minutes <= 3.0
        recent = daily.tail(20)
        support = float(recent["Low"].min())
        resistance = float(recent["High"].max())
        buffer_pct = 0.0005

        # Require a genuine breakout followed by a successful retest.
        # The second-last completed 5m candle is the breakout; the last is the retest.
        if len(bars5) < 8:
            continue
        prior_range = bars5.iloc[-8:-2]
        breakout_bar, retest_bar = bars5.iloc[-2], bars5.iloc[-1]
        retest_buffer = max(float(last15["Close"]) * 0.001, float(last15["Close"]) * 0.0005)
        if direction == "BUY":
            trend_ok = float(ema_fast.iloc[-1]) > float(ema_slow.iloc[-1]) and float(last15["Close"]) > float(ema_fast.iloc[-1])
            level = float(prior_range["High"].max())
            breakout_ok = float(breakout_bar["Close"]) > level and float(breakout_bar["Close"]) > float(breakout_bar["Open"])
            retest_ok = float(retest_bar["Low"]) <= level + retest_buffer and float(retest_bar["Close"]) > level and float(retest_bar["Close"]) > float(retest_bar["Open"])
            if not trend_ok or not breakout_ok or not retest_ok:
                continue
            last5 = retest_bar
            entry = float(last5["High"]) * (1 + buffer_pct)
            stop = float(last5["Low"]) * (1 - buffer_pct)
            risk_per_share = entry - stop
            target_2r = entry + 2 * risk_per_share
            # Require room for a 2R target before the recent 20-session resistance.
            if resistance > entry and resistance < target_2r:
                continue
            target = min(target_2r, resistance) if resistance > entry else target_2r
            # BUY only after price actually crosses the trigger. If it runs too far,
            # the planned entry is missed; never keep showing a stale WAIT/BUY plan.
            if ltp <= stop:
                side = "⛔ INVALID · STOP BREACHED"
            elif ltp >= target:
                side = "⚠️ MISSED · TARGET PASSED"
            elif ltp > entry * (1 + proximity_pct / 100):
                side = "⚠️ MISSED · PRICE RAN"
            elif not price_is_fresh:
                side = "⚠️ DATA STALE · NO TRADE"
            elif ltp >= entry:
                side = "🟢 BUY NOW"
            else:
                side = "⏳ WAIT"
        else:
            trend_ok = float(ema_fast.iloc[-1]) < float(ema_slow.iloc[-1]) and float(last15["Close"]) < float(ema_fast.iloc[-1])
            level = float(prior_range["Low"].min())
            breakout_ok = float(breakout_bar["Close"]) < level and float(breakout_bar["Close"]) < float(breakout_bar["Open"])
            retest_ok = float(retest_bar["High"]) >= level - retest_buffer and float(retest_bar["Close"]) < level and float(retest_bar["Close"]) < float(retest_bar["Open"])
            if not trend_ok or not breakout_ok or not retest_ok:
                continue
            last5 = retest_bar
            entry = float(last5["Low"]) * (1 - buffer_pct)
            stop = float(last5["High"]) * (1 + buffer_pct)
            risk_per_share = stop - entry
            target_2r = entry - 2 * risk_per_share
            if support < entry and support > target_2r:
                continue
            target = max(target_2r, support) if support < entry else target_2r
            # SELL only after price actually breaks below the trigger. If it falls
            # too far, the planned entry is missed; invalidate breached plans.
            if ltp >= stop:
                side = "⛔ INVALID · STOP BREACHED"
            elif ltp <= target:
                side = "⚠️ MISSED · TARGET PASSED"
            elif ltp < entry * (1 - proximity_pct / 100):
                side = "⚠️ MISSED · PRICE RAN"
            elif not price_is_fresh:
                side = "⚠️ DATA STALE · NO TRADE"
            elif ltp <= entry:
                side = "🔴 SELL NOW"
            else:
                side = "⏳ WAIT"

        if risk_per_share <= 0 or target <= 0:
            continue
        rr = abs(target - entry) / risk_per_share
        if rr < 1.99:
            continue
        quantity = int(2000 // risk_per_share)
        if quantity < 1:
            continue
        rows.append({
            "Signal": side, "Company": stock["Company"], "Symbol": stock["Symbol"],
            "LTP": round(ltp, 2), "Entry": round(entry, 2), "Stop-Loss": round(stop, 2),
            "Target": round(target, 2), "Quantity": quantity,
            "Planned Risk ₹": round(quantity * risk_per_share, 2),
            "Potential Reward ₹": round(quantity * abs(target - entry), 2),
            "RR": f"1:{rr:.2f}", "Daily Support": round(support, 2),
            "Daily Resistance": round(resistance, 2),
            "15m Trend": "Bullish" if direction == "BUY" else "Bearish",
            "5m Confirmation Time (IST)": (bars5.index[-1] + pd.Timedelta(minutes=5)).strftime("%d-%b %H:%M:%S"),
            "Signal Checked At (IST)": now.strftime("%d-%b-%Y %H:%M:%S"),
            "Latest Price Time (IST)": latest_price_time.strftime("%d-%b-%Y %H:%M:%S"),
            "Price Age (min)": round(price_age_minutes, 1),
            "Entry Distance %": round(abs(ltp - entry) / entry * 100, 3),
            "Yahoo Ticker": ticker,
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["Signal", "Entry Distance %", "Symbol"], ascending=[True, True, True])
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

st.title("📊 TradeMind India | Market & Trade Signals")
st.caption("Free-source index dashboard and Nifty 500 trade scanner. Market data may be delayed; verify all prices before trading.")
st.markdown("""
<style>
@keyframes trademindBlink { 50% { opacity: .28; } }
.trade-alert { padding:12px 14px; border-radius:10px; font-weight:800; margin:8px 0;
  animation:trademindBlink 1s linear infinite; border:1px solid currentColor; }
.buy-alert { color:#16834a; background:rgba(22,131,74,.10); }
.sell-alert { color:#c33b3b; background:rgba(195,59,59,.10); }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Risk & liquidity settings")
    min_avg_value_crore = st.number_input("Minimum 20-day average traded value (₹ crore)", min_value=0.0, max_value=100000.0, value=5.0, step=1.0)
    min_latest_value_crore = st.number_input("Minimum latest-session traded value (₹ crore)", min_value=0.0, max_value=100000.0, value=1.0, step=0.5)
    min_avg_volume = st.number_input("Minimum 20-day average volume (shares)", min_value=0, max_value=1_000_000_000, value=0, step=10000)
    min_relative_volume = st.number_input("Minimum relative volume (x)", min_value=0.0, max_value=100.0, value=0.75, step=0.25)
    proximity_pct = st.number_input("Alert when LTP is within entry (%)", min_value=0.05, max_value=1.0, value=0.15, step=0.05)
    refresh = st.button("🔄 Refresh market data", use_container_width=True)
    st.caption("Planned risk cap: ₹2,000 per trade · Minimum RR: 1:2")
    st.caption("Yahoo Finance data may be delayed or incomplete. Verify prices with your broker.")

if refresh:
    load_universe.clear()
    download_prices.clear()
    download_intraday.clear()
    download_index_history.clear()
    download_index_intraday.clear()
    download_global_futures_daily.clear()
    download_global_futures_intraday.clear()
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
        global_futures_daily = download_global_futures_daily()
        global_futures_intraday = download_global_futures_intraday()
        global_futures_signals = build_global_futures_signals(global_futures_daily, global_futures_intraday)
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
st.caption("Index support/resistance uses previous completed daily OHLC pivot levels (S1/S2/R1/R2). Yahoo Finance is an unofficial free source and may be delayed or incomplete.")

st.header("📍 Index BUY / SELL signals")
if market_open:
    index_signals = build_index_trade_signals(index_history, index_intraday)
else:
    index_signals = pd.DataFrame()
    st.info("Index entry signals are evaluated during NSE market hours only.")
if index_signals.empty:
    st.info("No confirmed index breakout setup right now. WAIT — no trade.")
else:
    active_buys = index_signals[index_signals["Signal"] == "🟢 BUY NOW"]
    active_sells = index_signals[index_signals["Signal"] == "🔴 SELL NOW"]
    for _, alert in active_buys.iterrows():
        st.markdown(f'<div class="trade-alert buy-alert">🟢 BUY NOW · {html.escape(str(alert["Index"]))} · Entry {alert["Entry"]:.2f} · SL {alert["Stop-Loss"]:.2f} · Target {alert["Target (2R)"]:.2f}</div>', unsafe_allow_html=True)
    for _, alert in active_sells.iterrows():
        st.markdown(f'<div class="trade-alert sell-alert">🔴 SELL NOW · {html.escape(str(alert["Index"]))} · Entry {alert["Entry"]:.2f} · SL {alert["Stop-Loss"]:.2f} · Target {alert["Target (2R)"]:.2f}</div>', unsafe_allow_html=True)
    st.dataframe(index_signals, use_container_width=True, hide_index=True)
st.caption("Signals are for the index spot level, not CE/PE option contracts. Entry is a trigger, target is 2R and stop-loss is based on the confirming 5-minute candle. Signals require a completed 15-minute trend and 5-minute breakout. Yahoo data may be delayed; stale prices are blocked. No trade is better than a weak setup.")

st.header("🌍 International commodity futures signals · Yahoo Finance")
st.caption("COMEX Gold (GC=F), COMEX Silver (SI=F), NYMEX WTI Crude (CL=F), NYMEX Natural Gas (NG=F). These are US-listed global futures, NOT MCX contracts. Prices and entries are in USD; contract risk is converted to INR using an approximate USD/INR rate.")
if global_futures_signals.empty:
    st.info("No confirmed international commodity breakout-retest setup, or Yahoo intraday data is unavailable. WAIT — no trade.")
else:
    global_buys = global_futures_signals[global_futures_signals["Signal"] == "🟢 BUY NOW"]
    global_sells = global_futures_signals[global_futures_signals["Signal"] == "🔴 SELL NOW"]
    for _, alert in global_buys.iterrows():
        st.markdown(f'<div class="trade-alert buy-alert">🟢 BUY NOW · {html.escape(str(alert["Instrument"]))} · Entry {alert["Entry (USD)"]:.4f} USD · SL {alert["Stop-Loss (USD)"]:.4f} USD · Target {alert["Target 2R (USD)"]:.4f} USD · Contracts {alert["Contracts within ₹2,000 risk"]}</div>', unsafe_allow_html=True)
    for _, alert in global_sells.iterrows():
        st.markdown(f'<div class="trade-alert sell-alert">🔴 SELL NOW · {html.escape(str(alert["Instrument"]))} · Entry {alert["Entry (USD)"]:.4f} USD · SL {alert["Stop-Loss (USD)"]:.4f} USD · Target {alert["Target 2R (USD)"]:.4f} USD · Contracts {alert["Contracts within ₹2,000 risk"]}</div>', unsafe_allow_html=True)
    st.dataframe(global_futures_signals,use_container_width=True,hide_index=True)
st.caption("Contract multipliers shown are standard exchange contract sizes. Confirm the exact active contract, expiry, broker margin and specifications before trading. Yahoo continuous futures symbols may roll and are not an executable contract identifier.")

liquid = metrics[
    (metrics["20D Avg Traded Value ₹"] >= min_avg_value_crore * 10_000_000)
    & (metrics["Today's Traded Value ₹"] >= min_latest_value_crore * 10_000_000)
    & (metrics["20D Avg Volume"] >= min_avg_volume)
    & (metrics["Relative Volume"].fillna(0) >= min_relative_volume)
].copy()
gainer_candidates = liquid[liquid["Monthly Change %"] > 0]
loser_candidates = liquid[liquid["Monthly Change %"] < 0]

if market_open:
    buy_signals = build_trade_signals(gainer_candidates, prices, intraday, "BUY", proximity_pct)
    sell_signals = build_trade_signals(loser_candidates, prices, intraday, "SELL", proximity_pct)
else:
    buy_signals = pd.DataFrame()
    sell_signals = pd.DataFrame()
    st.info("Market is closed. Live entry signals will be evaluated during NSE market hours.")

# Keep a balanced shortlist: strongest 10 BUY and 10 SELL setups.
# Sort by proximity to trigger; never manufacture setups to fill the list.
if not buy_signals.empty:
    buy_signals = buy_signals.sort_values(["Entry Distance %", "Planned Risk ₹"], ascending=[True, True]).head(10).reset_index(drop=True)
if not sell_signals.empty:
    sell_signals = sell_signals.sort_values(["Entry Distance %", "Planned Risk ₹"], ascending=[True, True]).head(10).reset_index(drop=True)

near_buys = buy_signals[buy_signals["Signal"] == "🟢 BUY NOW"] if not buy_signals.empty else pd.DataFrame()
near_sells = sell_signals[sell_signals["Signal"] == "🔴 SELL NOW"] if not sell_signals.empty else pd.DataFrame()
if not near_buys.empty or not near_sells.empty:
    for _, row in near_buys.iterrows():
        st.markdown(f'<div class="trade-alert buy-alert">🟢 BUY NOW · {html.escape(str(row["Symbol"]))} · Entry ₹{row["Entry"]:.2f} · SL ₹{row["Stop-Loss"]:.2f} · Target ₹{row["Target"]:.2f} · Qty {row["Quantity"]}</div>', unsafe_allow_html=True)
    for _, row in near_sells.iterrows():
        st.markdown(f'<div class="trade-alert sell-alert">🔴 SELL NOW · {html.escape(str(row["Symbol"]))} · Entry ₹{row["Entry"]:.2f} · SL ₹{row["Stop-Loss"]:.2f} · Target ₹{row["Target"]:.2f} · Qty {row["Quantity"]}</div>', unsafe_allow_html=True)

st.subheader(f"🟢 BUY setups · Monthly gainers ({len(buy_signals)})")
if buy_signals.empty:
    st.info("No confirmed BUY setup currently. No trade.")
else:
    st.dataframe(buy_signals.drop(columns=["Yahoo Ticker"]), use_container_width=True, hide_index=True)
st.divider()
st.subheader(f"🔴 SELL setups · Monthly losers ({len(sell_signals)})")
if sell_signals.empty:
    st.info("No confirmed SELL setup currently. No trade.")
else:
    st.dataframe(sell_signals.drop(columns=["Yahoo Ticker"]), use_container_width=True, hide_index=True)

st.caption("Times are shown in IST. Signals are blocked when Yahoo's latest 1-minute bar is over 3 minutes old. Plans are marked MISSED if price runs beyond the entry alert band, and INVALID if the stop is breached. 5m Confirmation Time is the close time of the confirming candle.")
st.caption("Entry is a planned trigger, not an order. Quantity is floored so calculated entry-to-stop risk does not exceed ₹2,000 before brokerage, taxes, slippage or gaps. Targets are rejected unless at least 1:2 RR is available.")
# Session trade logbook: records triggered entries and observes target/stop touches.
# Streamlit Community Cloud local/session state is not durable across restarts.
if "trademind_trade_log" not in st.session_state:
    st.session_state.trademind_trade_log = []

log_candidates = []
if not near_buys.empty:
    for _, r in near_buys.iterrows():
        log_candidates.append({"Market":"STOCK","Instrument":str(r["Symbol"]),"Side":"BUY","Entry":float(r["Entry"]),"Stop":float(r["Stop-Loss"]),"Target":float(r["Target"]),"LTP":float(r["LTP"])})
if not near_sells.empty:
    for _, r in near_sells.iterrows():
        log_candidates.append({"Market":"STOCK","Instrument":str(r["Symbol"]),"Side":"SELL","Entry":float(r["Entry"]),"Stop":float(r["Stop-Loss"]),"Target":float(r["Target"]),"LTP":float(r["LTP"])})
if not index_signals.empty:
    for _, r in index_signals.iterrows():
        if r["Signal"] in ("🟢 BUY NOW","🔴 SELL NOW"):
            log_candidates.append({"Market":"INDEX","Instrument":str(r["Index"]),"Side":"BUY" if "BUY" in r["Signal"] else "SELL","Entry":float(r["Entry"]),"Stop":float(r["Stop-Loss"]),"Target":float(r["Target (2R)"]),"LTP":float(r["LTP"])})

log_day = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d")
for item in log_candidates:
    key = (log_day, item["Market"], item["Instrument"], item["Side"], round(item["Entry"], 2))
    if not any(x["Key"] == key for x in st.session_state.trademind_trade_log):
        st.session_state.trademind_trade_log.append({"Key":key,"Date":log_day,"Market":item["Market"],"Instrument":item["Instrument"],"Side":item["Side"],"Entry":item["Entry"],"Stop-Loss":item["Stop"],"Target":item["Target"],"Last Price":item["LTP"],"Outcome":"OPEN","Logged At (IST)":pd.Timestamp.now(tz="Asia/Kolkata").strftime("%H:%M:%S")})

for item in st.session_state.trademind_trade_log:
    current = next((x for x in log_candidates if x["Market"] == item["Market"] and x["Instrument"] == item["Instrument"] and x["Side"] == item["Side"]), None)
    if current:
        item["Last Price"] = current["LTP"]
        price = current["LTP"]
        if item["Side"] == "BUY":
            stop_hit, target_hit = price <= item["Stop-Loss"], price >= item["Target"]
        else:
            stop_hit, target_hit = price >= item["Stop-Loss"], price <= item["Target"]
        if stop_hit and target_hit:
            item["Outcome"] = "AMBIGUOUS"
        elif stop_hit:
            item["Outcome"] = "LOSS"
        elif target_hit:
            item["Outcome"] = "WIN"

st.subheader("📒 Trade logbook · session record")
if st.session_state.trademind_trade_log:
    log_df = pd.DataFrame([{k:v for k,v in row.items() if k != "Key"} for row in st.session_state.trademind_trade_log])
    closed = log_df[log_df["Outcome"].isin(["WIN","LOSS"])]
    wins = int((closed["Outcome"] == "WIN").sum())
    losses = int((closed["Outcome"] == "LOSS").sum())
    a,b,d,e = st.columns(4)
    a.metric("Triggered entries",len(log_df))
    b.metric("Wins",wins)
    d.metric("Losses",losses)
    e.metric("Win rate",f"{wins/(wins+losses)*100:.1f}%" if wins+losses else "—")
    st.dataframe(log_df.drop(columns=["Logged At (IST)"],errors="ignore"),use_container_width=True,hide_index=True)
    st.download_button("Download logbook CSV",log_df.to_csv(index=False).encode("utf-8"),"trademind_session_logbook.csv","text/csv")
else:
    st.info("No triggered entries recorded in this app session yet. WAIT setups are not counted as trades.")
st.caption("Logbook limitation: this version records only while the app session is active. Download the CSV before closing/restarting; it is not yet a permanent cloud database. Outcomes are based on observed Yahoo prices and may miss intrabar order of touches.")

st.info("MCX-specific contracts are not used. The commodity scanner above uses international COMEX/NYMEX futures from Yahoo Finance only; do not treat these as MCX prices or contract recommendations.")
st.caption("Stock shortlist: maximum 10 BUY and 10 SELL setups, ranked by distance to entry. Index signals are spot-index levels, not tradable futures or option contracts.")
st.caption("Source: Nifty Indices constituent list and Yahoo Finance · " + pd.Timestamp.now(tz="Asia/Kolkata").strftime("Updated: %d %b %Y, %I:%M:%S %p IST"))
