# MARKET PULSE · NSE + MCX

A Streamlit dashboard for manual monitoring of NIFTY 50 stocks, NSE spot indices and MCX futures. It reads Dhan 5-minute market data, displays confirmed setups and does not place orders.

## Dashboard

- Up to six latest confirmed signals in each segment: NIFTY 50 stocks, NSE spot indices and MCX commodities.
- Signals are retained per instrument until a newer confirmed signal replaces them.
- Completed 5-minute candles only; dashboard refreshes every 60 seconds.
- BUY/SELL requires the breakout close to align with that instrument's own session open and previous close.
- NIFTY 50 stocks and MCX require reversal-pattern volume and breakout-volume confirmation.
- Spot indices do not use volume confirmation because dependable spot-index volume is unavailable.
- Risk-based share quantity is shown for NIFTY 50 stocks only. No position-size recommendation is made for indices or MCX.
- Optional browser sound alerts for new confirmed signals. The browser must remain open and sound must be enabled by a user click.

## Signal method

1. Detect a reversal pattern using the completed candles and trend context.
2. Require the key reversal candle's volume to exceed the preceding pattern candle for stocks and MCX.
3. Confirm only with the immediately following completed 5-minute candle closing beyond the pattern high (BUY) or low (SELL).
4. Require breakout volume of at least 1.75× the average volume of the five preceding completed candles for stocks and MCX.
5. Require the breakout close to be above both today's open and previous close for BUY, or below both for SELL.
6. Use the pattern structure for stop-loss and a 1:2 risk/reward target.

Spot indices use the same reversal, immediate-breakout, own-open/previous-close alignment, stop and target method, without volume checks.

## Operating windows

- NSE stocks: 09:00–16:00 IST scanner window; the 09:15 opening candle is required for price alignment.
- NSE spot indices: 09:15–15:30 IST.
- MCX: 09:00–21:30 IST; the 09:00 opening candle is required for price alignment.

A displayed confirmed signal remains retained even if the live price later moves back across the open or previous close. A newer confirmed signal for that instrument replaces it.

## Data and risk limitations

- NIFTY 50 constituents are loaded from the official NSE Indices CSV and cached for 24 hours. The scanner stops if it cannot validate exactly 50 unique symbols.
- Dhan API access, rate limits and data availability affect scanning. A connected feed means usable candle data was returned; it does not guarantee a signal passed every filter.
- Confirm contract, expiry, price, liquidity and market status with your broker before acting. Gaps, slippage, brokerage, taxes and execution quality can make actual losses exceed planned risk.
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
