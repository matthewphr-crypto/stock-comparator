# Intraday Stock Comparator

Compare up to 8 tickers side by side: momentum, relative volume, RSI, support/resistance,
pivots, VWAP, news, earnings dates and short interest, ranked by a configurable "bounce score".

Educational tool only. Not financial advice. Yahoo Finance data can be delayed or incomplete.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free (shareable link)

1. Put `app.py` and `requirements.txt` in a GitHub repo.
2. Go to https://share.streamlit.io, sign in with GitHub, pick the repo, and set the main file to `app.py`.

## Use it like a phone app

Open the deployed link in Safari or Chrome on your phone and choose "Add to Home Screen".
