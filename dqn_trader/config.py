"""Project settings. Change these to try other stocks, dates or costs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Yahoo Finance symbols for Indian markets: NSE stocks end in ".NS", BSE in ".BO".
STOCKS = {
    "NIFTY 50 index": "^NSEI",
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Infosys": "INFY.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India": "SBIN.NS",
    "ITC": "ITC.NS",
}

START_DATE = "2010-01-01"

# Walk-forward split. The agent never sees validation or test data while learning.
TRAIN_END = "2021-12-31"   # train:      START_DATE .. TRAIN_END
VAL_END = "2022-12-31"     # validation: picks the best checkpoint
                           # test:       VAL_END .. latest (held out, reported)

# Cost of one trade as a fraction of the amount traded, charged on every buy and
# every sell. 0.15% is a rough all-in figure for Indian equity delivery trades
# (STT 0.1%, exchange and SEBI charges, stamp duty, GST, brokerage, slippage).
TRANSACTION_COST = 0.0015

# DQN hyper-parameters
HIDDEN = (64, 64)
GAMMA = 0.95
LR = 5e-4
BATCH = 64
BUFFER = 50_000
TARGET_SYNC = 500          # steps between target-network copies
EPS_START, EPS_END = 1.0, 0.05
EPISODE_LEN = 252          # about one trading year per episode
EPISODES = 300
EVAL_EVERY = 5
REWARD_SCALE = 100.0       # log-returns are tiny; scaling helps learning

ACTIONS = ["HOLD", "BUY", "SELL"]


def safe_name(ticker: str) -> str:
    return ticker.replace("^", "").replace(".", "_").replace("/", "_")
