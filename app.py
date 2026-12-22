from __future__ import annotations

from datetime import date
from io import StringIO
import os
import time
import html
import json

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


def supabase_config():
    """Read optional Supabase credentials from Streamlit secrets or environment."""
    url = os.getenv("SUPABASE_URL", "")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    try:
        url = url or str(st.secrets["SUPABASE_URL"])
        key = key or str(st.secrets["SUPABASE_SERVICE_ROLE_KEY"])
    except Exception:
        pass
    return url.rstrip("/"), key


def load_persistent_trade_log():
    url, key = supabase_config()
    if not url or not key:
        return None
    try:
        response = requests.get(
            f"{url}/rest/v1/trademind_trade_log?select=payload&order=updated_at.asc",
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            timeout=12,
        )
        response.raise_for_status()
        return [row["payload"] for row in response.json() if isinstance(row.get("payload"), dict)]
    except Exception:
        return None


def save_persistent_trade_log(records):
    url, key = supabase_config()
    if not url or not key or not records:
        return False
    try:
        rows = []
        for item in records:
            payload = {k: v for k, v in item.items() if k != "Key"}
            key_value = "|".join(map(str, item.get("Key", ())))
            rows.append({"trade_key": key_value, "payload": payload})
        response = requests.post(
            f"{url}/rest/v1/trademind_trade_log?on_conflict=trade_key",
            headers={
                "apikey": key, "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
            json=rows, timeout=12,
        )
        response.raise_for_status()
        return True
    except Exception:
        return False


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
        # Reject index setups that are stretched away from their intraday VWAP or EMA5.
        typical = (frame["High"] + frame["Low"] + frame["Close"]) / 3
        volume = frame["Volume"].fillna(0) if "Volume" in frame.columns else pd.Series(0.0, index=frame.index)
        vwap = float((typical * volume).sum() / volume.sum()) if float(volume.sum()) > 0 else float(typical.mean())
        vwap_gap_pct = abs(ltp - vwap) / vwap * 100 if vwap > 0 else 999.0
        ema5_gap_pct = abs(ltp - float(fast)) / ltp * 100 if ltp > 0 else 999.0
        if vwap_gap_pct > 0.35 or ema5_gap_pct > 0.35:
            continue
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
            "15m Trend": "Bullish" if direction == "BUY" else "Bearish", "VWAP": round(vwap, 2),
            "VWAP Distance %": round(vwap_gap_pct, 2), "EMA5 Distance %": round(ema5_gap_pct, 2),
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



def build_market_bias(index_intraday):
    """Return a broad-market bias only when Nifty 50 has a clear 15m EMA trend."""
    minute = index_intraday.get("NIFTY 50")
    if minute is None or minute.empty:
        return "NEUTRAL"
    frame = minute.copy()
    frame.index = pd.to_datetime(frame.index)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    frame = frame.sort_index().loc[lambda x: x.index.date == now.date()].dropna(subset=["Close"])
    bars = frame["Close"].resample("15min", origin="start_day", offset="9h15min", label="left", closed="left").last()
    bars = bars.loc[(bars.index + pd.Timedelta(minutes=15)) <= now].dropna()
    if len(bars) < 13:
        return "NEUTRAL"
    fast = bars.ewm(span=5, adjust=False).mean().iloc[-1]
    slow = bars.ewm(span=13, adjust=False).mean().iloc[-1]
    close = float(bars.iloc[-1])
    if fast > slow and close > fast:
        return "BULLISH"
    if fast < slow and close < fast:
        return "BEARISH"
    return "NEUTRAL"


def build_trade_signals(candidates, daily_data, intraday_data, direction, proximity_pct=0.15, market_bias="NEUTRAL"):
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
        # Wilder-style daily ATR(14) provides a volatility-aware stop buffer.
        prev_close = daily["Close"].shift(1)
        true_range = pd.concat([
            daily["High"] - daily["Low"],
            (daily["High"] - prev_close).abs(),
            (daily["Low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr14 = float(true_range.tail(14).mean())
        atr_pct = atr14 / float(daily["Close"].iloc[-1]) * 100 if float(daily["Close"].iloc[-1]) > 0 else 0.0
        # Session VWAP from Yahoo 1-minute typical price and volume.
        typical = (minute["High"] + minute["Low"] + minute["Close"]) / 3
        vol = minute["Volume"].fillna(0) if "Volume" in minute.columns else pd.Series(0.0, index=minute.index)
        if float(vol.sum()) > 0:
            vwap = float((typical * vol).sum() / vol.sum())
        else:
            vwap = float(typical.mean())
        vwap_distance_pct = abs(ltp - vwap) / vwap * 100 if vwap > 0 else 0.0
        # Keep the filter adaptive: a little wider for naturally volatile stocks.
        max_vwap_gap_pct = max(0.35, min(0.75, 0.40 * atr_pct))
        if vwap_distance_pct > max_vwap_gap_pct:
            continue
        # Trend EMA confirms direction; EMA5 proximity separately prevents late entries.
        ema5_value = float(ema_fast.iloc[-1])
        ema5_distance_pct = abs(ltp - ema5_value) / ltp * 100 if ltp > 0 else 999.0
        max_ema5_gap_pct = max(0.25, min(0.60, 0.30 * atr_pct))
        if ema5_distance_pct > max_ema5_gap_pct:
            continue
        # Broad-market filter blocks only a clearly opposite Nifty trend.
        if (direction == "BUY" and market_bias == "BEARISH") or (direction == "SELL" and market_bias == "BULLISH"):
            continue
        buffer_pct = 0.0005

        # Require a genuine breakout followed by a successful retest.
        # The second-last completed 5m candle is the breakout; the last is the retest.
        if len(bars5) < 8:
            continue
        prior_range = bars5.iloc[-8:-2]
        breakout_bar, retest_bar = bars5.iloc[-2], bars5.iloc[-1]
        retest_buffer = max(float(last15["Close"]) * 0.001, float(last15["Close"]) * 0.0005)
        # Confirm breakout participation when Yahoo provides usable 5m volume.
        prior_volumes = prior_range["Volume"].fillna(0) if "Volume" in prior_range.columns else pd.Series(dtype=float)
        breakout_volume = float(breakout_bar.get("Volume", 0) or 0)
        median_prior_volume = float(prior_volumes.median()) if not prior_volumes.empty else 0.0
        volume_confirmed = not (median_prior_volume > 0 and breakout_volume > 0) or breakout_volume >= 1.15 * median_prior_volume
        if not volume_confirmed:
            continue
        if direction == "BUY":
            trend_ok = float(ema_fast.iloc[-1]) > float(ema_slow.iloc[-1]) and float(last15["Close"]) > float(ema_fast.iloc[-1])
            level = float(prior_range["High"].max())
            breakout_ok = float(breakout_bar["Close"]) > level and float(breakout_bar["Close"]) > float(breakout_bar["Open"])
            retest_ok = float(retest_bar["Low"]) <= level + retest_buffer and float(retest_bar["Close"]) > level and float(retest_bar["Close"]) > float(retest_bar["Open"])
            if not trend_ok or not breakout_ok or not retest_ok:
                continue
            last5 = retest_bar
            entry = float(last5["High"]) * (1 + buffer_pct)
            structure_stop = float(last5["Low"]) * (1 - buffer_pct)
            stop = structure_stop - 0.10 * atr14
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
            structure_stop = float(last5["High"]) * (1 + buffer_pct)
            stop = structure_stop + 0.10 * atr14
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
            "Daily Resistance": round(resistance, 2), "VWAP": round(vwap, 2),
            "VWAP Distance %": round(vwap_distance_pct, 2), "EMA5 Distance %": round(ema5_distance_pct, 2), "ATR(14) %": round(atr_pct, 2),
            "Breakout Volume / Median": round(breakout_volume / median_prior_volume, 2) if median_prior_volume > 0 else None,
            "Nifty Trend": market_bias,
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

liquid = metrics[
    (metrics["20D Avg Traded Value ₹"] >= min_avg_value_crore * 10_000_000)
    & (metrics["Today's Traded Value ₹"] >= min_latest_value_crore * 10_000_000)
    & (metrics["20D Avg Volume"] >= min_avg_volume)
    & (metrics["Relative Volume"].fillna(0) >= min_relative_volume)
].copy()
# BUY only monthly gainers and SELL only monthly losers. Also reject a fresh
# directional entry once the stock has already moved more than 2% today
# from the previous completed close, to avoid chasing an extended move.
gainer_candidates = liquid[
    (liquid["Monthly Change %"] > 0)
    & (liquid["Session Change vs Previous Close %"] <= 2.0)
]
loser_candidates = liquid[
    (liquid["Monthly Change %"] < 0)
    & (liquid["Session Change vs Previous Close %"] >= -2.0)
]

if market_open:
    nifty_market_bias = build_market_bias(index_intraday)
    buy_signals = build_trade_signals(gainer_candidates, prices, intraday, "BUY", proximity_pct, nifty_market_bias)
    sell_signals = build_trade_signals(loser_candidates, prices, intraday, "SELL", proximity_pct, nifty_market_bias)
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

st.caption("Times are shown in IST. Signals are blocked when Yahoo's latest 1-minute bar is over 3 minutes old. Plans are marked MISSED if price runs beyond the entry alert band, and INVALID if the stop is breached. Stock signals also require proximity to session VWAP and EMA5, breakout volume, Nifty 50 trend and daily ATR. Entries far from VWAP or EMA5 are rejected. Stops include a small ATR buffer beyond the retest structure.")
st.caption("Entry is a planned trigger, not an order. Quantity is floored so calculated entry-to-stop risk does not exceed ₹2,000 before brokerage, taxes, slippage or gaps. Targets are rejected unless at least 1:2 RR is available.")
# Session trade logbook: records triggered entries and observes target/stop touches.
# Streamlit Community Cloud local/session state is not durable across restarts.
if "trademind_trade_log" not in st.session_state:
    restored_log = load_persistent_trade_log()
    st.session_state.trademind_trade_log = restored_log if restored_log is not None else []
    for restored in st.session_state.trademind_trade_log:
        restored["Key"] = (restored.get("Date", ""), restored.get("Market", ""),
                           restored.get("Instrument", ""), restored.get("Side", ""),
                           round(float(restored.get("Entry", 0)), 2))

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

# Monitor every open trade from the underlying intraday feed, not only while
# its original BUY NOW / SELL NOW signal remains on the shortlist.
# This prevents a triggered trade from becoming untracked when its signal disappears.
monitor_prices = {}
for ticker, frame in intraday.items():
    if frame is None or frame.empty:
        continue
    observed = frame.copy()
    observed.index = pd.to_datetime(observed.index)
    if getattr(observed.index, "tz", None) is not None:
        observed.index = observed.index.tz_convert("Asia/Kolkata").tz_localize(None)
    observed = observed.sort_index()
    session = observed.loc[observed.index.date == pd.Timestamp.now(tz="Asia/Kolkata").date()].dropna(subset=["Close"])
    if not session.empty:
        monitor_prices[("STOCK", ticker.removesuffix(".NS"))] = float(session.iloc[-1]["Close"])

for label, frame in index_intraday.items():
    if frame is None or frame.empty:
        continue
    observed = frame.copy()
    observed.index = pd.to_datetime(observed.index)
    if getattr(observed.index, "tz", None) is not None:
        observed.index = observed.index.tz_convert("Asia/Kolkata").tz_localize(None)
    observed = observed.sort_index()
    session = observed.loc[observed.index.date == pd.Timestamp.now(tz="Asia/Kolkata").date()].dropna(subset=["Close"])
    if not session.empty:
        monitor_prices[("INDEX", label)] = float(session.iloc[-1]["Close"])

for item in st.session_state.trademind_trade_log:
    if item["Outcome"] != "OPEN":
        continue
    price = monitor_prices.get((item["Market"], item["Instrument"]))
    if price is None:
        continue
    item["Last Price"] = price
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

# Persist after adding new entries and applying the latest observed outcomes.
db_configured = bool(supabase_config()[0] and supabase_config()[1])
db_saved = save_persistent_trade_log(st.session_state.trademind_trade_log) if db_configured else False

st.subheader("📒 Trade logbook · cloud-backed record" if db_configured else "📒 Trade logbook · session record")
if not db_configured:
    st.warning("Permanent logbook is not connected yet. Create the Supabase table using supabase_trade_log.sql, then add SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY to Streamlit app Secrets. Until then, records last only for this app session.")
elif not db_saved and st.session_state.trademind_trade_log:
    st.warning("Cloud logbook save failed. Your current session records are still visible; check Supabase connection and secrets.")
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
st.caption("Logbook records are saved to Supabase when configured; without its credentials, records remain session-only. Outcomes use the latest observed Yahoo price, so intrabar stop/target ordering can still be missed. Export CSV regularly as a backup.")

st.info("Commodity scanner removed. TradeMind currently displays stock and index signals only.")
st.caption("Stock shortlist: BUY signals come only from monthly gainers; SELL signals come only from monthly losers. Fresh BUY entries are blocked after a move above +2% from the previous close, and fresh SELL entries after a move below -2%. Maximum 10 per side, ranked by distance to entry. Index signals are spot-index levels, not tradable futures or option contracts.")
st.caption("Source: Nifty Indices constituent list and Yahoo Finance · " + pd.Timestamp.now(tz="Asia/Kolkata").strftime("Updated: %d %b %Y, %I:%M:%S %p IST"))
