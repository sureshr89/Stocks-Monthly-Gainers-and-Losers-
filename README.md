# Market Pulse · NSE + MCX

A Streamlit dashboard for manual monitoring of NIFTY 50 stocks, NSE spot indices, index options, MCX futures and MCX options. Market data is read from Dhan. The app displays research signals only and never places orders.

## Dashboard sections

- Live index direction: NIFTY 50, BANK NIFTY, SENSEX, FINNIFTY and MIDCPNIFTY, classified by live price versus the current session open.
- NIFTY 50 directional options engine: replaces the NIFTY candlestick-reversal signal with a multi-factor model using NIFTY spot OHLC structure, front-month NIFTY futures price/OI/volume, futures VWAP, and successive CE/PE option-chain OI/volume/premium snapshots. NIFTY spot volume is never used.
- Other NSE spot indices retain the existing completed 5-minute reversal-pattern signals.
- Index options (CE/PE): a bullish spot signal selects a CE; a bearish spot signal selects a PE. Premium entry, structural stop, 1:2 target and whole-lot position sizing are shown when the contract passes the data and liquidity checks.
- NSE stock signals: up to six latest qualified NIFTY 50 constituent signals, with share quantity calculated against a ₹1,000 maximum planned loss per trade.
- MCX futures signals: completed 15-minute reversal patterns, with whole-lot sizing against a ₹2,000 maximum planned loss per trade.
- MCX options (CE/PE): a qualified MCX futures signal sets option direction. Premium candles determine the indicative entry, structural stop and 1:2 target.
- Lord Ganesha and Goddess Lakshmi devotional artwork and daily rotating prayers.
- Optional browser sound alerts. The browser must remain open and sound must be enabled by a user click.

Both MCX Futures and MCX Options panels remain visible when the MCX market is closed or live data is unavailable. Outside the session, new scans pause; retained suggestions remain visible.

## Signal method

1. Only completed candles are evaluated. The dashboard refreshes every 60 seconds.
2. Entry reference is the completed reversal candle close; no following candle is required for price or volume confirmation.
3. NSE stocks use a completed 5-minute reversal candle. Its volume must be strictly greater than 1.5× the average volume of the five immediately preceding completed 5-minute candles.
4. NSE spot indices use a completed 5-minute reversal pattern without a volume filter because dependable spot-index volume is unavailable.
5. MCX futures use completed 15-minute reversal candles. Engulfing checks the immediately preceding opposite-colour candle only; Hammer and Shooting Star are judged by the reversal candle's shape; Morning/Evening Star retain their three-candle structure without an additional prior-trend filter. The reversal candle's volume must be strictly greater than 1.5× the average volume of the five immediately preceding completed 15-minute candles.
6. NIFTY 50 direction alignment applies to stock signals. Each stock, index and MCX underlying must also pass its own daily-open alignment.
7. Stops are derived from the reversal pattern's structure. Targets use a 1:2 risk/reward ratio.

The 1.5× volume threshold is strict: exactly 1.5× does not pass. The reversal candle is excluded from its own five-candle baseline.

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
- The structural stop uses the last three completed option candles; the target is 2R.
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
