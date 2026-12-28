# Nifty 50 5-Minute Reversal Scanner

A compact Streamlit dashboard for monitoring ten bullish/bearish price-action reversal setups across five pattern families across the current Nifty 50 constituents. The scanner uses completed 5-minute candles, immediate breakout confirmation, synchronized Nifty 50 advance/decline breadth, and explicit risk levels.

## Dashboard
- Compact Nifty 50 advance/decline breadth panel with synchronized coverage.
- Top three fresh, Nifty-aligned setups, ranked by relative breakout volume and then recency. Redundant index snapshot tiles have been removed; breadth is the market-direction gate.
- Per-stock exclusion reasons and the complete strategy rule summary.
- Compact responsive layout with consistent typography, reduced spacing and mobile-friendly signal cards.
- Auto-refresh controls and manual refresh.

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
- Up to three fresh signals are retained for 10 minutes and cleared when breadth is mixed, unavailable or reverses.

## Data limitations
- Constituents are loaded from the official NSE Indices Nifty 50 CSV and cached for 24 hours. The app stops if it cannot validate exactly 50 unique symbols.
- Intraday and daily price history comes from Yahoo Finance using .NS symbols and ^NSEI. Yahoo Finance is unofficial and may delay, omit, revise or rate-limit data. Refresh frequency does not guarantee a new quote.
- A 50-of-50 synchronized breadth requirement is deliberately conservative and may make the dashboard unavailable when even one constituent feed is missing.
- Confirm prices, liquidity and market status with your broker. Stops, targets and planned risk do not account for gaps, slippage, brokerage, taxes or execution quality. A 1:2 target is not guaranteed.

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
