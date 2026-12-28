# MARKET PULSE · NSE + MCX

A mobile-friendly Streamlit dashboard for manual monitoring of NSE cash-equity and MCX futures reversal signals. It uses Dhan 5-minute OHLCV history and does not place orders.

## Dashboard
- Separate NSE and MCX signal-card sections; up to 10 qualified signals per market.
- Completed 5-minute candles only; dashboard refreshes every 60 seconds.
- NSE market breadth is calculated from all 50 current Nifty 50 constituents at one common candle timestamp.
- Signal cards show direction, pattern, entry, stop-loss, 1:2 target, freshness and breakout-volume multiple. NSE cards show risk-based share quantity; MCX cards show whole-lot sizing and planned rupee risk capped at ₹2,000.
- Optional browser sound alerts for newly qualified signals. The browser must remain open and sound must be enabled by a user click.

## Strategy

### Reversal patterns
The scanner checks bullish/bearish engulfing, hammer/shooting star, morning/evening star, piercing line/dark cloud cover, and tweezer bottom/top.

### Both volume checks are required
1. **Pattern volume:** the key reversal candle must have greater volume than the preceding candle in that pattern. For morning/evening star, the third candle is compared with the middle candle.
2. **Breakout volume:** the immediate next completed candle must have volume at least **1.75 × the average volume of the five completed candles immediately before it**. Missing, invalid or zero-baseline volume fails closed.

The breakout-volume calculation is shared by NSE and MCX and covered by unit tests.

### Confirmation and market filters
- The pattern is on the penultimate completed candle. Only the immediately following completed candle can confirm it.
- BUY requires that candle to close strictly above the pattern high; SELL requires it to close strictly below the pattern low.
- The six candles used for setup and prior-five volume checks must be consecutive 5-minute candles from the current IST session.
- NSE requires the stock's 09:15 opening candle; BUY must be above its open and SELL below.
- MCX requires its 09:00 opening candle; BUY must be above that contract's daily open and SELL below.
- NSE BUY/SELL direction must align with sufficiently broad Nifty advance/decline breadth. Incomplete, stale or mixed breadth blocks NSE signals.
- Signals older than 10 minutes are not displayed as fresh.
- NSE scanning window: 09:00–16:00 IST. MCX scanning window: 09:00–21:30 IST.
- EMA 9, VWAP and 1-hour confirmation are not used.

### Trade plan
- Entry: immediate breakout candle close.
- Stop: pattern low for BUY or pattern high for SELL; star patterns use the full three-candle range.
- Target: 1:2 risk/reward.
- NSE quantity: floor(₹2,000 / entry-to-stop risk), whole cash-equity shares.
- MCX quantity: whole exchange lots only. Per-lot rupee risk uses the contract-specific rupees-per-point multiplier and the stop distance; lots = floor(₹2,000 / per-lot risk). If one lot exceeds ₹2,000, the MCX setup is blocked. Contract multipliers must be checked against current MCX contract specifications; margins are separate from stop-loss risk.
- Planned risk excludes gaps, slippage, brokerage, taxes and other charges; actual losses can exceed it.
- Up to 10 fresh NSE signals are retained for 10 minutes and cleared when breadth is mixed, unavailable or reverses. MCX signals are ranked by breakout-volume multiple and freshness.

## Data and risk limitations
- Nifty 50 constituents are loaded from the official NSE Indices CSV and cached for 24 hours. The scanner stops if it cannot validate exactly 50 unique symbols.
- Dhan API access and rate limits affect data availability. A connected feed means usable candle data was returned; it does not guarantee the latest candle is current or that a signal passed every filter.
- Confirm contract, expiry, price, liquidity and market status with your broker before acting. Gaps, slippage, brokerage, taxes and execution quality can make actual loss exceed the planned amount. Signals and a 1:2 target do not guarantee profitability.
- This dashboard is for screening and education only; it is not investment advice and does not place trades.

## Dhan API setup
1. Activate the Dhan Data APIs plan.
2. Generate an access token in your Dhan account.
3. In Streamlit Cloud, open **App settings → Secrets** and add:

   `DHAN_CLIENT_ID = "your_dhan_client_id"`

   `DHAN_ACCESS_TOKEN = "your_access_token"`

4. Save and reboot the app. Dhan access tokens expire; renew them through Dhan and update Streamlit Secrets when required.

Never paste credentials into chat or commit them to GitHub.

## Run locally
Python 3.10+ recommended.

    git clone https://github.com/sureshr89/Stocks-Monthly-Gainers-and-Losers-.git
    cd Stocks-Monthly-Gainers-and-Losers-
    python -m venv .venv
    pip install -r requirements.txt
    streamlit run app.py

Run unit tests:

    python -m unittest discover -s tests -v

## Deploy
Deploy through https://share.streamlit.io/, select branch `main`, and set the app file to `app.py`.
