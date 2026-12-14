"""A simple long-or-cash trading environment (no short selling, no leverage).

Each trading day, after the close, the agent picks HOLD, BUY or SELL:
  BUY  -> be fully invested in the stock from now on
  SELL -> be fully in cash from now on
  HOLD -> keep the current position
The trade fills at that day's close. The reward is the next day's log return of
the portfolio, minus the transaction cost whenever the position changes.
"""
import numpy as np

from .config import REWARD_SCALE


class TradingEnv:
    def __init__(self, close: np.ndarray, states: np.ndarray, cost: float):
        assert len(close) == len(states)
        self.close = close.astype(np.float64)
        self.states = states
        self.logret = np.diff(np.log(self.close))  # logret[t] = day t -> t+1
        self.cost = cost
        self.n_features = states.shape[1] + 1     # + current position

    def reset(self, start: int = 0, end: int | None = None, position: int = 0):
        self.t = start
        self.end = (len(self.close) - 1) if end is None else min(end, len(self.close) - 1)
        self.pos = position
        return self._obs()

    def _obs(self):
        return np.append(self.states[self.t], np.float32(self.pos))

    def step(self, action: int):
        new_pos = self.pos if action == 0 else (1 if action == 1 else 0)
        traded = new_pos != self.pos
        r = new_pos * self.logret[self.t]
        if traded:
            r += np.log(1 - self.cost)
        self.pos = new_pos
        self.t += 1
        done = self.t >= self.end
        return self._obs(), float(r * REWARD_SCALE), done, {"traded": traded, "logret": r}


def backtest(close: np.ndarray, positions: np.ndarray, cost: float, start_cash: float = 100_000.0):
    """positions[t] = position held from close t to close t+1 (0 or 1).
    Returns the equity curve (len(close)) and the total cost paid."""
    equity = np.empty(len(close))
    cash_value = start_cash
    prev = 0
    costs = 0.0
    equity[0] = cash_value
    for t in range(len(close) - 1):
        p = int(positions[t])
        if p != prev:
            fee = cash_value * cost
            costs += fee
            cash_value -= fee
            prev = p
        if p:
            cash_value *= close[t + 1] / close[t]
        equity[t + 1] = cash_value
    return equity, costs


def metrics(equity: np.ndarray, positions: np.ndarray | None = None, costs: float = 0.0):
    rets = np.diff(equity) / equity[:-1]
    years = max(len(equity) / 252, 1e-9)
    total = equity[-1] / equity[0] - 1
    cagr = (equity[-1] / equity[0]) ** (1 / years) - 1
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(equity)
    max_dd = (equity / peak - 1).min()
    out = {
        "total_return_pct": 100 * total,
        "cagr_pct": 100 * cagr,
        "sharpe": float(sharpe),
        "max_drawdown_pct": 100 * max_dd,
        "final_value": float(equity[-1]),
        "costs_paid": float(costs),
    }
    if positions is not None:
        pos = np.asarray(positions[:-1])
        out["trades"] = int(np.abs(np.diff(np.concatenate([[0], pos]))).sum())
        out["time_in_market_pct"] = 100 * float(pos.mean()) if len(pos) else 0.0
    return out
