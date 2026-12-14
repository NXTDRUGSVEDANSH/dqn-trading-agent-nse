"""Train the DQN trading agent on one stock and print the held-out test results.

    python train_agent.py RELIANCE.NS
    python train_agent.py ^NSEI --episodes 200 --seeds 3
"""
import argparse

from dqn_trader.train import train

p = argparse.ArgumentParser()
p.add_argument("ticker", nargs="?", default="^NSEI")
p.add_argument("--episodes", type=int, default=300)
p.add_argument("--seeds", type=int, default=3, help="train several agents, keep the best on validation")
a = p.parse_args()

s = train(a.ticker, episodes=a.episodes, seeds=a.seeds)
print()
for name, per in s["periods"].items():
    ag, bh = per["agent"], per["buy_and_hold"]
    print(f"{name:10s} {per['start']} -> {per['end']}  "
          f"agent {ag['total_return_pct']:7.2f}% (Sharpe {ag['sharpe']:.2f}, {ag['trades']} trades)  |  "
          f"buy-and-hold {bh['total_return_pct']:7.2f}% (Sharpe {bh['sharpe']:.2f})")
print("\nResults saved in results/. Start the dashboard with: python -m streamlit run dashboard.py")
