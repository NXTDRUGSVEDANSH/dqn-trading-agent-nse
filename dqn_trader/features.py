"""Turn prices into the numbers the agent sees each day (its state).

Every feature on day t uses only data up to the close of day t, so there is no
look-ahead. Scaling stats come from the training period only.
"""
import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    logret = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for w in (1, 2, 5, 10, 20, 60):
        f[f"ret_{w}d"] = np.log(c / c.shift(w))
    f["vol_10d"] = logret.rolling(10).std()
    f["vol_20d"] = logret.rolling(20).std()
    for w in (10, 20, 50, 200):
        f[f"gap_sma{w}"] = c / c.rolling(w).mean() - 1
    f["rsi_14"] = (_rsi(c) - 50) / 50
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["drawdown_60d"] = c / c.rolling(60).max() - 1
    v = df.get("Volume", pd.Series(0.0, index=df.index)).astype(float)
    if (v > 0).mean() > 0.9:
        f["volume_z"] = np.log((v + 1) / (v.rolling(20).mean() + 1))
    else:  # indices on Yahoo often have no volume
        f["volume_z"] = 0.0
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def fit_scaler(train_feats: pd.DataFrame):
    mu = train_feats.mean().values
    sd = train_feats.std().replace(0, 1).values
    return mu, sd


def scale(feats: pd.DataFrame, mu, sd) -> np.ndarray:
    return np.clip((feats.values - mu) / sd, -5, 5).astype(np.float32)
