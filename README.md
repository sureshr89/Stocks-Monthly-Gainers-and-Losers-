# Nifty 500 Monthly Gainers & Losers

A Streamlit stock screener for Nifty 500 equities, powered by Yahoo Finance daily OHLCV data.

## Features

- Separate **Monthly Losers** and **Monthly Gainers** tables.
- Monthly performance versus the previous calendar month's final available close.
- Both tables require **LTP < Open** on the latest available daily candle.
- Liquidity filters based on 20-session average traded value and average volume.
- Relative-volume filter (latest available volume divided by 20-session average volume).
- Biggest monthly percentage movers rank first; ties prioritize higher 20-day average traded value.
- Filtered-stock table, summary metrics, CSV downloads, cached data, and manual refresh.
- One-minute refresh of Nifty 50 (`^NSEI`) and Nifty 100 (`^CNX100`) index quotes during regular NSE cash-market hours (09:15–15:30 IST), when Yahoo Finance supplies minute bars.
- One-minute refresh of stock LTP/current-session volume during market hours, with the daily history used for monthly returns and 20-session liquidity averages.

## Run locally

Python 3.10+ recommended.

\`\`\`bash
git clone https://github.com/sureshr89/Stocks-Monthly-Gainers-and-Losers-.git
cd Stocks-Monthly-Gainers-and-Losers-
python -m venv .venv
\`\`\`

Activate the environment:

- macOS/Linux: \`. .venv/bin/activate\`
- Windows PowerShell: \`.venv\\Scripts\\Activate.ps1\`

Install and run:

\`\`\`bash
pip install -r requirements.txt
streamlit run app.py
\`\`\`

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Create a new app and select this GitHub repository.
3. Choose branch \`main\` and main file path \`app.py\`.
4. Deploy. Dependencies are declared in \`requirements.txt\`.

## Data and calculations

- Constituents are loaded from the Nifty Indices Nifty 500 CSV endpoint.
- Indian Yahoo Finance symbols use the \`.NS\` suffix.
- Monthly return = (latest available daily Close − previous calendar month's final available Close) / previous calendar month's final available Close × 100.
- Displayed LTP is the latest daily Close available from Yahoo Finance. It is not guaranteed to be a live quote.
- The LTP-below-Open filter compares the latest available daily Close and Open from the same daily candle.
- 20-day average traded value = mean of daily Close × Volume over up to 20 available sessions. This is a liquidity proxy.
- Yahoo Finance is unofficial and can delay, omit, or rate-limit data. One-minute index and stock values are indicative, not exchange-grade real-time quotes; refresh frequency does not guarantee a new quote each minute. Check live broker prices, spreads, and market depth before trading.
- Optional environment variable \`NIFTY500_CSV_URL\` can override the constituents CSV URL; the replacement CSV must contain a \`Symbol\` column.

For screening and education only; not investment advice.
