"""DQN trading agent dashboard. Start it with:

    python -m streamlit run dashboard.py

and open http://localhost:8501 in your browser.
Simulation only: this app never connects to a broker or places real trades.
"""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import theme as T
from dqn_trader import config as C
from dqn_trader.data import csv_path, download
from dqn_trader.train import train

st.set_page_config(page_title="DQN trading agent", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(T.CSS, unsafe_allow_html=True)

PERIODS = {
    "test": ("Held out", "data the agent never saw while learning"),
    "validation": ("Validation", "used to pick which checkpoint to keep"),
    "train": ("Training", "the agent learned on these years, so returns here are not evidence"),
}

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Stock")
    names = list(C.STOCKS) + ["Other symbol"]
    choice = st.selectbox("Pick a stock", names)
    ticker = st.text_input("Yahoo symbol (NSE ends in .NS)", "RELIANCE.NS") if choice == "Other symbol" else C.STOCKS[choice]
    have_data = csv_path(ticker).exists()
    st.caption(f"Price history: {'on disk' if have_data else 'not downloaded yet'}")
    if st.button("1. Download latest data", width="stretch"):
        with st.spinner(f"Downloading {ticker} from Yahoo Finance..."):
            try:
                df = download(ticker)
                st.success(f"{len(df)} days, {df.index[0].date()} to {df.index[-1].date()}")
                have_data = True
            except Exception as e:
                st.error(f"Download failed: {e}. Check the symbol and your connection.")

    st.header("Training")
    episodes = st.slider("Episodes per agent", 50, 1000, C.EPISODES, 50)
    seeds = st.slider("Agents to train (best one kept)", 1, 5, 3)
    cost_bps = st.number_input("Transaction cost per trade (%)", 0.0, 1.0, C.TRANSACTION_COST * 100, 0.05)
    if st.button("2. Train agent", width="stretch", disabled=not have_data):
        C.TRANSACTION_COST = cost_bps / 100
        bar = st.progress(0.0, "Starting")
        try:
            train(ticker, episodes=episodes, seeds=seeds, progress=lambda f, t: bar.progress(f, t), log=lambda *_: None)
            bar.progress(1.0, "Done")
        except Exception as e:
            st.error(f"Training stopped: {e}")

    st.header("Walk-forward split")
    st.caption(f"Train {C.START_DATE} to {C.TRAIN_END}  ·  validation to {C.VAL_END}  ·  everything after that is held out.")

# ---------------- results ----------------
out = C.RESULTS_DIR / C.safe_name(ticker)
if not (out / "metrics.json").exists():
    st.markdown(
        f"<div class='mast'><h1>DQN trading agent</h1>"
        f"<span class='sym'>{ticker}</span></div>", unsafe_allow_html=True)
    st.info("No agent has been trained on this stock yet. In the sidebar, download the "
            "price history, then train an agent. Three agents over 300 episodes takes "
            "one to three minutes on a laptop.")
    st.stop()

summary = json.loads((out / "metrics.json").read_text())

st.markdown(
    f"<div class='mast'><h1>DQN trading agent</h1><span class='sym'>{ticker}</span>"
    f"<span class='meta'>Backtest simulation on historical prices. No broker, no real trades, "
    f"not investment advice.</span></div>", unsafe_allow_html=True)

period = st.radio("Period", list(PERIODS), horizontal=True, label_visibility="collapsed",
                  format_func=lambda p: PERIODS[p][0])
per = summary["periods"][period]
bt = pd.read_csv(out / f"{period}_backtest.csv", parse_dates=["date"])
ag, bh = per["agent"], per["buy_and_hold"]

# ---- the verdict: the spread against buy-and-hold ----
delta = ag["total_return_pct"] - bh["total_return_pct"]
colour = T.sign_colour(delta)
verb = "beat" if delta >= 0 else "trailed"
seen = " <span class='seen'>These are years the agent trained on, so this is not evidence.</span>" if period == "train" else ""

st.markdown(f"""
<div class="verdict">
  <div class="q">Against buy-and-hold, {PERIODS[period][1]}</div>
  <p class="n" style="color:{colour}">{delta:+.2f} pts</p>
  <div class="against">
    <div>DQN agent<b style="color:{T.sign_colour(ag['total_return_pct'])}">{ag['total_return_pct']:.2f}%</b></div>
    <div>Buy-and-hold<b style="color:{T.sign_colour(bh['total_return_pct'])}">{bh['total_return_pct']:.2f}%</b></div>
    <div>Period<b>{per['start']} to {per['end']}</b></div>
    <div>Trading days<b>{per['days']:,}</b></div>
  </div>
  <p class="terms">The agent {verb} buy-and-hold by {abs(delta):.2f} percentage points after
  {summary['transaction_cost']*100:.2f}% costs on every trade, paying
  ₹{ag['costs_paid']:,.0f} in costs across {ag['trades']} trades.{seen}</p>
</div>
""", unsafe_allow_html=True)

# ---- metric rail ----
# Total return is deliberately absent: the verdict above already carries it,
# and repeating it here would spend the eye's attention twice on one number.
rows = [("CAGR", "cagr_pct", "%", True), ("Sharpe", "sharpe", "", True),
        ("Max drawdown", "max_drawdown_pct", "%", True)]
cells = []
for label, key, unit, signed in rows:
    d = ag[key] - bh[key]
    cells.append(
        f"<div class='cell'><div class='k'>{label}</div>"
        f"<div class='v' style='color:{T.sign_colour(ag[key])}'>{ag[key]:,.2f}{unit}</div>"
        f"<div class='d' style='color:{T.sign_colour(d)}'>{d:+.2f} vs buy-and-hold</div></div>")
cells.append(f"<div class='cell'><div class='k'>Trades</div><div class='v'>{ag['trades']}</div>"
             f"<div class='d flat'>over {per['days']:,} days</div></div>")
cells.append(f"<div class='cell'><div class='k'>Time in market</div>"
             f"<div class='v'>{ag['time_in_market_pct']:.0f}%</div>"
             f"<div class='d flat'>rest held in cash</div></div>")
st.markdown("<div class='rail'>" + "".join(cells) + "</div>", unsafe_allow_html=True)

# ---- price, trades, position ----
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.05)
fig.add_trace(go.Scatter(x=bt.date, y=bt.close, name="Close", line=dict(color=T.NEUTRAL, width=1.4)), 1, 1)
buys, sells = bt[bt.trade == "BUY"], bt[bt.trade == "SELL"]
fig.add_trace(go.Scatter(x=buys.date, y=buys.close, mode="markers", name="Bought",
                         marker=dict(symbol="triangle-up", size=9, color=T.UP)), 1, 1)
fig.add_trace(go.Scatter(x=sells.date, y=sells.close, mode="markers", name="Sold",
                         marker=dict(symbol="triangle-down", size=9, color=T.DOWN)), 1, 1)
fig.add_trace(go.Scatter(x=bt.date, y=bt.position, name="Holding the stock", line_shape="hv",
                         fill="tozeroy", line=dict(color=T.NEUTRAL, width=1),
                         fillcolor="rgba(91,107,122,.22)"), 2, 1)
fig.update_layout(**T.plotly_layout(520, "Where the agent bought and sold"))
fig.update_yaxes(gridcolor=T.RULE, row=2, col=1, tickvals=[0, 1], ticktext=["cash", "held"])
st.plotly_chart(fig, width="stretch")

# ---- equity ----
eq = go.Figure()
eq.add_trace(go.Scatter(x=bt.date, y=bt.agent_equity, name="DQN agent",
                        line=dict(color=T.sign_colour(delta), width=2)))
eq.add_trace(go.Scatter(x=bt.date, y=bt.buy_hold_equity, name="Buy-and-hold",
                        line=dict(color=T.NEUTRAL, width=1.5, dash="dot")))
eq.update_layout(**T.plotly_layout(400, "Portfolio value from ₹1,00,000"))
st.plotly_chart(eq, width="stretch")

with st.expander("Side-by-side metrics"):
    table = pd.DataFrame({"DQN agent": ag, "Buy-and-hold": bh}).T
    table.columns = [c.replace("_pct", " %").replace("_", " ") for c in table.columns]
    st.dataframe(table.style.format("{:,.2f}"), width="stretch")

with st.expander("How training went"):
    log = pd.read_csv(out / "train_log.csv")
    tc = go.Figure()
    shades = ["#12B76A", "#6E7B88", "#E5484D", "#3F8F6A", "#9AA6B1"]
    for i, (seed, g) in enumerate(log.groupby("seed")):
        c = shades[i % len(shades)]
        tc.add_trace(go.Scatter(x=g.episode, y=g.episode_return_pct.rolling(10, min_periods=1).mean(),
                                name=f"agent {seed+1} training", line=dict(color=c, width=1.3)))
        v = g.dropna(subset=["val_return_pct"])
        tc.add_trace(go.Scatter(x=v.episode, y=v.val_return_pct, mode="lines+markers",
                                name=f"agent {seed+1} validation",
                                line=dict(color=c, width=1.3, dash="dot"), marker=dict(size=5)))
    tc.update_layout(**T.plotly_layout(380, "Episode return %, training against validation"))
    st.plotly_chart(tc, width="stretch")
    b = summary["best_checkpoint"]
    st.caption(f"Kept agent {b['seed']+1} at episode {b['episode']}, the best validation Sharpe ({b['score']:.2f}).")

    qf = go.Figure()
    for k, n, c in (("q_hold", "hold", T.NEUTRAL), ("q_buy", "buy", T.UP), ("q_sell", "sell", T.DOWN)):
        qf.add_trace(go.Scatter(x=bt.date, y=bt[k], name=n, line=dict(color=c, width=1.3)))
    qf.update_layout(**T.plotly_layout(320, "What the agent thought each action was worth"))
    st.plotly_chart(qf, width="stretch")

with st.expander("Every day of the backtest"):
    st.dataframe(bt, width="stretch")
