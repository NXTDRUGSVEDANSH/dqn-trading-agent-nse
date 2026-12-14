"""Download and load daily price data for Indian stocks."""
import pandas as pd

from .config import DATA_DIR, START_DATE, safe_name


def csv_path(ticker: str):
    return DATA_DIR / f"{safe_name(ticker)}.csv"


def download(ticker: str, start: str = START_DATE) -> pd.DataFrame:
    """Fetch daily OHLCV from Yahoo Finance (needs internet) and save it to data/."""
    import yfinance as yf

    df = yf.Ticker(ticker).history(start=start, auto_adjust=True, actions=False)
    if df is None or df.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no data for {ticker}. Check the symbol "
            "(NSE stocks end in .NS) or try again in a minute (rate limit)."
        )
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path(ticker))
    return df


def load(ticker: str) -> pd.DataFrame:
    """Load a saved CSV. Also accepts CSVs downloaded by hand (e.g. from the NSE
    website) as long as they have a date column and a close-price column."""
    path = csv_path(ticker)
    if not path.exists():
        raise FileNotFoundError(f"No data for {ticker}. Run: python fetch_data.py {ticker}")
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    date_col = next((cols[k] for k in ("date", "datetime", "timestamp") if k in cols), df.columns[0])
    close_col = next((cols[k] for k in ("close", "adj close", "close price", "closing price", "ltp") if k in cols), None)
    if close_col is None:
        raise ValueError(f"{path.name} has no Close column")
    out = pd.DataFrame(index=pd.to_datetime(df[date_col], dayfirst=False))
    out.index.name = "Date"
    out["Close"] = pd.to_numeric(df[close_col].astype(str).str.replace(",", ""), errors="coerce").values
    vol_col = next((cols[k] for k in ("volume", "shares traded", "total traded quantity") if k in cols), None)
    out["Volume"] = pd.to_numeric(df[vol_col], errors="coerce").values if vol_col else 0.0
    out = out.dropna(subset=["Close"]).sort_index()
    return out[~out.index.duplicated()]
