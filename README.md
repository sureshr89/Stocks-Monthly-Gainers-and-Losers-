# Market Pulse · NSE + MCX

A Streamlit dashboard for manual monitoring of NIFTY 50 stocks, NSE spot indices, index options, MCX futures and MCX options. Market data is read from Dhan. The app displays research signals only and never places orders.

## Dashboard sections

- Live index direction: NIFTY 50, BANK NIFTY, SENSEX, FINNIFTY and MIDCPNIFTY, classified by live price versus the current session open.
- NIFTY 50 directional options engine: replaces the NIFTY candlestick-reversal signal with a multi-factor model using NIFTY spot OHLC structure, front-month NIFTY futures price/OI/volume, futures VWAP, and successive CE/PE option-chain OI/volume/premium snapshots. NIFTY spot volume is never used.
- Other NSE spot indices retain the existing completed 5-minute reversal-pattern signals.
- NIFTY options (CE/PE): the multi-factor NIFTY score selects long CE or PE only after futures OI and two option-chain snapshots confirm direction. The panel shows premium entry, SL, T1/T2/T3, Greeks, liquidity and whole-lot sizing.
- NSE stock signals: up to six latest qualified NIFTY 50 constituent signals, with share quantity calculated against a ₹1,000 maximum planned loss per trade.
- MCX futures signals: completed 15-minute reversal patterns, with whole-lot sizing against a ₹2,000 maximum planned loss per trade.
- MCX options (CE/PE): a qualified MCX futures signal sets option direction. Premium candles determine the indicative entry, structural stop and 1:2 target.
- Lord Ganesha and Goddess Lakshmi devotional artwork and daily rotating prayers.
- Optional browser sound alerts. The browser must remain open and sound must be enabled by a user click.

Both MCX Futures and MCX Options panels remain visible when the MCX market is closed or live data is unavailable. Outside the session, new scans pause; retained suggestions remain visible.

## Signal method

1. Only completed candles are evaluated. The dashboard refreshes every 60 seconds.
2. NIFTY 50 direction is no longer based on a candlestick-reversal pattern. Spot index OHLC is used only for price structure and EMA context; spot-index volume is never used.
3. NIFTY futures supply traded volume and OI. The engine classifies long buildup, short buildup, short covering and long unwinding; compares the latest futures volume with the five preceding completed one-minute bars; and calculates session VWAP from futures volume.
4. NIFTY option-chain snapshots are compared across refreshes. CE/PE OI changes are interpreted together with premium changes to estimate writing/unwinding; cumulative option volume deltas are also measured around ATM. A first snapshot is only a warm-up.
5. A NIFTY signal requires valid futures OI, two comparable option-chain snapshots, a bullish or bearish score of at least 70/100, and at least a 15-point gap over the opposing score. Otherwise the result is NO TRADE.
6. NIFTY option selection is long-only: BUY CE for bullish direction and BUY PE for bearish direction. The premium stop uses the last three completed option candles; targets are 1R, 1.5R and 2R. Whole-lot sizing is capped by the existing ₹2,000 planned-risk budget.
7. Other NSE spot indices retain their completed 5-minute reversal-pattern signals. NSE stocks retain their completed 5-minute reversal and volume filters. MCX futures retain their completed 15-minute reversal and volume filters.

NIFTY futures OI/volume and option-chain changes are participation inputs. OI changes do not prove which participant initiated a position; the engine requires price/premium confirmation and fails closed when comparable snapshots are unavailable.

## Per-trade risk and position sizing

| Segment | Maximum planned loss per trade | Position sizing |
|---|---:|---|
| NSE stocks | ₹1,000 | Whole shares, rounded down |
| Index options | ₹2,000 | Whole exchange lots, rounded down |
| MCX futures | ₹2,000 | Whole exchange lots, rounded down |
| MCX options | ₹2,000 | Whole exchange lots, rounded down |

The risk budget is per trade, not a daily or portfolio-wide limit. Position sizing uses the distance between entry and stop multiplied by shares/contracts/lots.

If a qualified MCX futures signal needs more than ₹2,000 risk for one minimum lot, the directional signal is still displayed with its entry, stop, target and one-lot risk, but is marked **SKIP** with zero lots and zero quantity. It must not be treated as tradeable within the configured budget.

If one lot of an index or MCX option exceeds its ₹2,000 budget, the suggestion is not marked READY; the reason is displayed. Premium outlay is separate from planned loss.

Actual losses can exceed planned risk because of gaps, slippage, brokerage, taxes, liquidity and execution quality. Confirm contract, expiry, lot size, price and market status with your broker before acting.

## Options selection

- Legacy index/MCX option suggestions use the nearest eligible expiry at least seven calendar days away. NIFTY 50 uses the nearest Dhan-listed expiry at least one calendar day away (same-day expiry is skipped).
- ATM/ITM contracts are screened for two-sided quotes, volume, open interest, spread, Delta and Theta.
- Option entry is based on the latest completed premium candle available at or before the underlying spot-signal completion time.
- The NIFTY structural stop uses the last three completed option candles; targets are 1R, 1.5R and 2R. Other option panels retain their existing 2R target.
- Option levels are retained with the signal rather than automatically trailed.
- Missing chain data, contract metadata, candles, Greeks, lot size or liquidity fails closed. Suggestions are not orders.

## Operating windows

- NSE stocks: 09:00–16:00 IST scanner window; the 09:15 opening candle is required for daily-open alignment.
- NSE spot indices and index options: 09:15–15:30 IST.
- MCX futures and options: 09:00–21:30 IST; the 09:00 opening candle is required for daily-open alignment.

Signals are retained per instrument until replaced by a newer qualified signal, subject to the app's bounded in-session history. A later live-price move does not retroactively change a signal's original entry, stop or target.

## Data limitations

- NIFTY 50 constituents are loaded from the official NSE Indices CSV and cached for 24 hours. The scanner stops if it cannot validate exactly 50 unique symbols.
- Dhan API access, rate limits, market hours and data availability affect scanning. A connected feed does not mean a signal passed every filter.
- NIFTY option-chain OI/volume changes are calculated from successive snapshots held in the running Streamlit session; a restart requires a new warm-up snapshot. These changes are estimates, not proof of trader intent.
- NIFTY futures history must include Dhan OI values; if futures OI or comparable option-chain snapshots are unavailable, the NIFTY engine fails closed to NO TRADE.
- The dashboard refreshes on a 60-second REST polling cycle; 09:25, 10:00 and 13:30 IST are decision checkpoints, not guaranteed alerts.
- Greeks, bid/ask spreads and option-chain liquidity are snapshots, not guarantees.
- This dashboard is for screening and education only. It is not investment advice and does not place trades.

## Dhan API setup

1. Activate the Dhan Data APIs plan.
2. Generate an access token in your Dhan account.
3. In Streamlit Cloud, open **App settings → Secrets** and add:

   `DHAN_CLIENT_ID = "your_dhan_client_id"`

   `DHAN_ACCESS_TOKEN = "your_dhan_access_token"`

4. Save and reboot the app. Dhan access tokens expire; renew them through Dhan and update Streamlit Secrets when required.

Never paste credentials into chat or commit them to GitHub.

## Run locally

Python 3.10+ is recommended.

```bash
git clone https://github.com/sureshr89/Stocks-Monthly-Gainers-and-Losers-.git
cd Stocks-Monthly-Gainers-and-Losers-
python -m venv .venv
pip install -r requirements.txt
streamlit run app.py
```

Run unit tests:

```bash
python -m unittest discover -s tests -v
python -m compileall -q .
```

## Deploy

Deploy through https://share.streamlit.io/, select branch `main`, and set the app file to `app.py`.
