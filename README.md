# MARKET PULSE · NSE + MCX

A Streamlit dashboard for manual monitoring of NIFTY 50 stocks, NSE spot indices and MCX futures. It reads Dhan market data and does not place orders.

## Dashboard

- Up to six latest qualified reversal-candle signals in each segment: NIFTY 50 stocks, NSE spot indices and MCX commodities.
- Signals are retained per instrument until a newer qualified reversal signal replaces them.
- Only completed candles are evaluated; the dashboard refreshes every 60 seconds.
- Entry is the reversal candle close. No following candle is required for price confirmation or volume confirmation.
- NSE stock signals use a completed 5-minute reversal candle and require that candle's volume to be strictly greater than 1.75× the average volume of its five preceding completed 5-minute candles.
- NSE spot-index signals use a completed 5-minute reversal candle. No volume filter is applied because dependable spot-index volume is unavailable.
- MCX underlying signals use a completed 15-minute reversal candle and require that candle's volume to be strictly greater than 1.75× the average volume of its five preceding completed 15-minute candles.
- MCX Options Suggestions translate a qualified underlying direction into a CE/PE idea; option premium candles determine the indicative entry, stop and target. No orders are placed.
- A separate **INDICES · OPTIONS BUY SUGGESTIONS** section in the main dashboard mirrors the MCX options cards and translates qualified spot-index reversals into NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY and SENSEX CE/PE suggestions with premium-based entry, structural stop, 1:2 target and whole-lot sizing.
- Existing direction alignment, pattern-based stop-loss and 1:2 risk/reward target rules remain. Risk-based share quantity is shown for NIFTY 50 stocks only.
- Optional browser sound alerts for new signals. The browser must remain open and sound must be enabled by a user click.

## Signal method

1. Detect a reversal pattern from completed candles and trend context.
2. For NSE stocks, test only the 5-minute reversal candle's volume against the average of the five immediately preceding completed 5-minute candles. The ratio must be strictly greater than 1.75×.
3. For NSE spot indices, use the completed 5-minute reversal pattern without a volume test.
4. For MCX, test only the 15-minute reversal candle's volume against the average of the five immediately preceding completed 15-minute candles. The ratio must be strictly greater than 1.75×.
5. Generate the signal when the reversal candle completes. No immediate 1-minute or 5-minute confirmation candle is fetched or required.
6. Keep the existing NIFTY 50 direction alignment for stock signals and each instrument's own today's-open alignment.
7. Use the reversal pattern's structural stop-loss and a 1:2 risk/reward target.

The 1.75× threshold is strict: exactly 1.75× does not pass. The reversal candle is excluded from its own five-candle baseline.

## MCX options selection and sizing

- Select the nearest Dhan-listed MCX option expiry with at least 7 calendar days remaining; do not force a contract if none qualifies.
- Compare ATM and ITM contracts only. Require live two-sided quotes, non-zero volume and OI, a spread no wider than 2%, usable Greeks, Delta between 0.50–0.80 (absolute value), and estimated daily Theta no greater than 2% of premium. Rank passing contracts by Delta near 0.65, lower proportional Theta/IV/spread and stronger volume/OI.
- Use the selected option's completed 5-minute candles available at or before the underlying signal completion time. Entry reference is the latest such candle close; stop is the lowest low of the last three completed option candles; target is 2R. The levels are stored with the signal and are not trailed.
- MCX option sizing uses a maximum planned-loss budget of ₹2,000. Quantity is rounded down to whole exchange lots using option premium risk per unit and the lot size from Dhan's instrument master. If one lot exceeds ₹2,000 planned risk, reject the suggestion. Premium outlay is displayed separately.
- Dhan limits option-chain calls to one unique request every three seconds. Greeks/spreads are snapshots, not guarantees. Missing chain data, candles, Greeks, lot size or liquidity means no suggestion.

## NSE/BSE index options

The main dashboard's **INDICES · OPTIONS BUY SUGGESTIONS** section checks the same five-minute completed-candle reversal pattern and today's-open / index-direction alignment used for spot-index signals. A qualified bullish signal selects a CE; a bearish signal selects a PE. It uses Dhan's index option-chain API, requires at least 7 calendar days to expiry, filters for liquid ATM/ITM contracts with usable Greeks and tight spreads, and derives entry from the latest completed option candle available at the spot-signal time. The stop is the lowest low of the last three completed option candles, with a 1:2 target. Position size is rounded down to whole lots under a ₹2,000 planned-loss budget; if one lot exceeds the budget, no suggestion is shown. SENSEX options use the BSE derivatives segment; the other supported indices use NSE derivatives. Missing chain data, contract metadata, candles or liquidity fails closed. This is a suggestion-only scanner and never places orders.

## Operating windows

- NSE stocks: 09:00–16:00 IST scanner window; the 09:15 opening candle is required for today's-open alignment.
- NSE spot indices: 09:15–15:30 IST.
- MCX: 09:00–21:30 IST; the 09:00 opening candle is required for today's-open alignment.

A retained signal remains displayed until a newer qualifying reversal signal for that instrument replaces it. A later move in live price does not retroactively change the signal's entry.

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
