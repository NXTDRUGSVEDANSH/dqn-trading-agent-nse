# DQN Trading Agent for Indian Stocks

A Deep Q-Network (DQN) agent that learns when to **buy, hold or sell** NSE stocks
(or the NIFTY 50 index) from daily price history, then gets compared with simply
buying and holding on years it never saw during training.

**Simulation only.** It runs backtests on historical data. It never connects to a
broker or places a real trade, and its output is not investment advice.

## What's inside

| Path | What it does |
|---|---|
| `dqn_trader/dqn.py` | Double DQN from scratch in NumPy: MLP Q-network, Adam, Huber loss, replay buffer, target network |
| `dqn_trader/env.py` | Long-or-cash trading environment, backtester and metrics (return, CAGR, Sharpe, max drawdown) |
| `dqn_trader/features.py` | 16 state features: multi-day returns, volatility, SMA gaps, RSI, MACD, drawdown, volume |
| `dqn_trader/data.py` | Downloads daily prices from Yahoo Finance (`.NS` symbols) and loads CSVs |
| `dqn_trader/train.py` | Training loop, checkpoint selection on validation, final backtests |
| `dqn_trader/config.py` | Stocks, date split, transaction cost and hyper-parameters |
| `fetch_data.py` | Command-line data download |
| `train_agent.py` | Command-line training |
| `dashboard.py` | Streamlit dashboard at http://localhost:8501 |

## Run it on Windows

You need Python 3.10 or newer (https://www.python.org/downloads/, tick
"Add python.exe to PATH" during install).

1. Unzip this folder and open it in Command Prompt (`cd path\to\dqn-trader`).
2. One-time setup (creates `.venv` and installs the packages):
   ```
   setup.bat
   ```
3. Start the dashboard:
   ```
   run_dashboard.bat
   ```
   It opens **http://localhost:8501** in your browser. Press Ctrl+C in the window to stop it.
4. In the sidebar pick a stock, click **1. Download latest data**, then **2. Train agent**.
   Training 3 agents x 300 episodes takes about 1 to 3 minutes on a laptop CPU.

Command-line alternative (after `setup.bat`, with `.venv\Scripts\activate`):
```
python fetch_data.py                       # downloads all stocks in config.py
python train_agent.py RELIANCE.NS          # trains and prints test results
python -m streamlit run dashboard.py       # dashboard at http://localhost:8501
```

If Yahoo Finance is blocked or rate-limited, download a daily price CSV by hand
(for example from the NSE website) and save it as `data/RELIANCE_NS.csv`
(symbol with `.` and `^` replaced). It needs a `Date` column and a `Close` column.

## How it works

**State** (what the agent sees after each close): 16 scaled features plus whether
it currently holds the stock. Scaling uses training-period statistics only.

**Actions:** HOLD (keep position), BUY (go fully into the stock), SELL (go fully to cash).
No short selling or leverage, which matches a normal cash-segment account.

**Reward:** the next day's log return of the portfolio, minus a 0.15% cost
whenever the position changes. Trades fill at that day's closing price.

**Learning (off-policy, model-free):** the agent explores with epsilon-greedy
actions, stores transitions in a replay buffer, and trains on random mini-batches.
The Double DQN target uses the online network to pick the next action and a
slowly updated target network to score it, which cuts Q-value over-estimation.

**Honest evaluation (walk-forward split):**
- Train: 2010 to 2021, random one-year episodes
- Validation: 2022, used only to pick the best checkpoint (by Sharpe)
- Test: 2023 to today, held out and reported

Buy-and-hold pays the same 0.15% when it buys on day one.

## What to expect

Daily price features carry very little signal, and DQN overfits easily, so the
agent often looks great on the training years and loses to buy-and-hold on the
test years once costs are counted. The dashboard shows all three periods so you
can see this. Ideas to try: more agents (`--seeds 5`), a higher cost to discourage
over-trading, fewer features, a larger `EPISODE_LEN`, prioritized replay, a dueling
network, or training on several stocks at once.

## Stack
Python, NumPy (the neural network and DQN), pandas, yfinance (data), Streamlit and Plotly (dashboard).
