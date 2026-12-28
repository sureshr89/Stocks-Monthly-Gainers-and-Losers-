# Nifty 50 5-Minute Reversal Scanner

A compact Streamlit dashboard for monitoring ten bullish/bearish price-action reversal setups across five pattern families across the current Nifty 50 constituents. The scanner uses completed 5-minute candles, immediate breakout confirmation, synchronized Nifty 50 advance/decline breadth, and explicit risk levels.

## Dashboard
- Nifty direction and synchronized advance/decline breadth.
- Up to 10 fresh Nifty-aligned reversal signal cards, ranked by breakout relative volume and then recency.
- Separate NSE and MCX sections. NSE uses Dhan historical 5-minute candles. MCX displays live Dhan quotes for the nearest active Crude Oil, Gold, Silver and Natural Gas futures contracts, including Mini/Micro variants when listed.
- Refresh runs automatically every 30 seconds.

## Strategy rules
### Patterns
- Bullish and bearish engulfing: the reversal candle engulfs the prior real body and full high/low range, with a larger real body.
- Hammer and shooting star: body no more than 35% of range; reversal wick at least twice the body; opposite wick no longer than the body; prior closes must show the relevant trend.
- Morning and evening star: directional first candle, small middle body, and a larger reversal candle closing beyond the first candle midpoint.
- Piercing Line / Dark Cloud Cover: reversal candle opens beyond the prior range and closes through the prior candle midpoint.
- Tweezer Bottom / Tweezer Top: opposite-colour candles with matching lows/highs within 0.05% (minimum ₹0.01).

### Pattern-candle volume confirmation\n- Engulfing, Hammer/Shooting Star, Piercing/Dark Cloud and Tweezer: the key second/reversal candle volume must exceed the first candle volume.\n- Morning/Evening Star: third candle volume must exceed the middle (second) candle volume.\n\n### Confirmation and filters
- Pattern candle is the penultimate completed 5-minute candle. Only the immediately following completed candle can confirm it.
- BUY requires a close strictly above the pattern high; SELL requires a close strictly below the pattern low.
- All six bars used by the prior-five volume comparison and setup must be from the current IST session.
- The exact 09:15 IST opening candle must be available. BUY must close above that stock open; SELL must close below it.
- Breakout volume must exceed each of the five immediately preceding completed candles. Missing volume fails closed.
- All 50 Nifty 50 constituents must have a valid common completed 5-minute timestamp. Advances greater than declines permits BUY only; declines greater than advances permits SELL only. Equal, stale or incomplete breadth blocks signals.
- EMA 9, VWAP and 1-hour confirmation are not used.

### Trade plan
- Entry: breakout candle close.
- Stop: pattern low for BUY / pattern high for SELL; star patterns use the full three-candle range. A setup is rejected if its stop is on the wrong side of entry.
- Target: 1:2 risk/reward.
- Quantity: floor(₹2,000 / absolute entry-to-stop distance), whole cash-equity shares.
- Up to ten fresh signals are retained for 10 minutes and cleared when breadth is mixed, unavailable or reverses.

## Data limitations
- Constituents are loaded from the official NSE Indices Nifty 50 CSV and cached for 24 hours. The app stops if it cannot validate exactly 50 unique symbols.
- NSE intraday history comes from the Dhan Trading API using NSE cash-segment symbols. Configure DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Streamlit Secrets; never commit credentials. Dhan historical 5-minute data has provider request limits and may be unavailable outside the subscribed API plan.
- A 50-of-50 synchronized breadth requirement is deliberately conservative and may make the dashboard unavailable when even one constituent feed is missing.
- Confirm prices, liquidity and market status with your broker. Stops, targets and planned risk do not account for gaps, slippage, brokerage, taxes or execution quality. A 1:2 target is not guaranteed.

## Dhan API setup
1. Activate the Dhan Data APIs plan for live market feed and intraday chart data.
2. Copy your Dhan Client ID and generate an access token from Dhan account settings.
3. In Streamlit Cloud, open **App settings → Secrets** and add:

   `DHAN_CLIENT_ID = "your_dhan_client_id"`\n   \n   `DHAN_ACCESS_TOKEN = "your_access_token"`

4. Save and reboot the app. The app will stop with a clear message if the token is missing or invalid. Do not paste the token into chat or commit it to GitHub.

MCX live quotes are requested from Dhan using its instrument master and quote endpoint. Dhan's v2 intraday chart documentation lists 1, 5, 15, 25 and 60-minute OHLCV candles across active exchange segments, including MCX. The current scanner uses 5-minute NSE candles and shows live MCX futures quote snapshots. MCX signals remain disabled until the user's MCX strategy is specified and verified.

## Run locally
Python 3.10+ recommended.

    git clone https://github.com/sureshr89/Stocks-Monthly-Gainers-and-Losers-.git
    cd Stocks-Monthly-Gainers-and-Losers-
    python -m venv .venv
    pip install -r requirements.txt
    streamlit run app.py

## Deploy
Deploy through https://share.streamlit.io/, select branch main, and set the app file to app.py.

For screening and education only; not investment advice.
