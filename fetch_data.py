"""Download daily prices for Indian stocks from Yahoo Finance into data/.

    python fetch_data.py                 # all stocks listed in dqn_trader/config.py
    python fetch_data.py TCS.NS ^NSEI    # just these symbols
"""
import sys

from dqn_trader.config import STOCKS
from dqn_trader.data import download

tickers = sys.argv[1:] or list(STOCKS.values())
for t in tickers:
    try:
        df = download(t)
        print(f"{t:14s} {len(df):5d} days  {df.index[0].date()} -> {df.index[-1].date()}")
    except Exception as e:
        print(f"{t:14s} FAILED: {e}")
