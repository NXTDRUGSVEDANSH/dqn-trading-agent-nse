"""Train the DQN on the training years, pick the best checkpoint on validation,
then report on the held-out test period against buy-and-hold."""
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .data import load
from .dqn import DQNAgent, ReplayBuffer
from .env import TradingEnv, backtest, metrics
from .features import fit_scaler, make_features, scale


def prepare(ticker):
    df = load(ticker)
    feats = make_features(df)
    close = df.loc[feats.index, "Close"].values
    dates = feats.index
    tr = np.where(dates <= C.TRAIN_END)[0]
    va = np.where((dates > C.TRAIN_END) & (dates <= C.VAL_END))[0]
    te = np.where(dates > C.VAL_END)[0]
    if len(tr) < C.EPISODE_LEN + 50 or len(va) < 50 or len(te) < 50:
        raise ValueError(
            f"Not enough data for {ticker}: {len(tr)} train, {len(va)} validation, "
            f"{len(te)} test days. It needs data from before {C.TRAIN_END} through today."
        )
    mu, sd = fit_scaler(feats.iloc[tr])
    states = scale(feats, mu, sd)
    return dict(dates=dates, close=close, states=states, feats=feats, mu=mu, sd=sd,
                ranges={"train": (tr[0], tr[-1]), "validation": (va[0], va[-1]), "test": (te[0], te[-1])})


def run_policy(agent, env, a, b):
    """Greedy run over days a..b. Returns positions (len b-a+1), actions, q-values."""
    s = env.reset(a, b, position=0)
    pos, acts, qs = [], [], []
    done = False
    while not done:
        q = agent.q_values(s[None])[0]
        act = int(np.argmax(q))
        s, _, done, _ = env.step(act)
        pos.append(env.pos); acts.append(act); qs.append(q)
    pos.append(env.pos); acts.append(0); qs.append(agent.q_values(s[None])[0])
    return np.array(pos), np.array(acts), np.array(qs)


def evaluate(agent, env, close, a, b):
    pos, acts, qs = run_policy(agent, env, a, b)
    c = close[a:b + 1]
    eq, costs = backtest(c, pos, C.TRANSACTION_COST)
    bh_pos = np.ones_like(pos)
    bh_eq, bh_costs = backtest(c, bh_pos, C.TRANSACTION_COST)
    return dict(pos=pos, acts=acts, qs=qs, equity=eq, bh_equity=bh_eq,
                agent=metrics(eq, pos, costs), buy_and_hold=metrics(bh_eq, bh_pos, bh_costs))


def train(ticker, episodes=C.EPISODES, seeds=1, progress=None, log=print):
    """progress(fraction, text) is an optional callback for the dashboard."""
    P = prepare(ticker)
    close, states = P["close"], P["states"]
    env = TradingEnv(close, states, C.TRANSACTION_COST)
    tr_a, tr_b = P["ranges"]["train"]
    va_a, va_b = P["ranges"]["validation"]
    out_dir = C.RESULTS_DIR / C.safe_name(ticker)
    out_dir.mkdir(parents=True, exist_ok=True)

    best = {"score": -np.inf}
    rows = []
    t0 = time.time()
    total = episodes * seeds
    for seed in range(seeds):
        agent = DQNAgent(env.n_features, len(C.ACTIONS), C.HIDDEN, C.LR, C.GAMMA, seed=seed)
        buf = ReplayBuffer(C.BUFFER, env.n_features, agent.rng)
        steps = 0
        for ep in range(episodes):
            eps = max(C.EPS_END, C.EPS_START - (C.EPS_START - C.EPS_END) * ep / (0.7 * episodes))
            start = int(agent.rng.integers(tr_a, tr_b - C.EPISODE_LEN))
            s = env.reset(start, start + C.EPISODE_LEN, position=int(agent.rng.integers(2)))
            done, ep_r, losses = False, 0.0, []
            while not done:
                a = agent.act(s, eps)
                s2, r, done, _ = env.step(a)
                buf.add(s, a, r, s2, float(done))
                s, ep_r = s2, ep_r + r
                steps += 1
                if len(buf) >= 1000:
                    losses.append(agent.learn(buf.sample(C.BATCH)))
                if steps % C.TARGET_SYNC == 0:
                    agent.sync_target()
            row = {"seed": seed, "episode": ep + 1, "epsilon": eps,
                   "episode_return_pct": 100 * (np.exp(ep_r / C.REWARD_SCALE) - 1),
                   "loss": float(np.mean(losses)) if losses else np.nan}
            if (ep + 1) % C.EVAL_EVERY == 0 or ep == episodes - 1:
                ev = evaluate(agent, env, close, va_a, va_b)
                m = ev["agent"]
                row["val_return_pct"], row["val_sharpe"] = m["total_return_pct"], m["sharpe"]
                score = m["sharpe"]
                if score > best["score"]:
                    best = {"score": score, "seed": seed, "episode": ep + 1}
                    agent.save(out_dir / "model.npz", mu=P["mu"], sd=P["sd"],
                               feature_names=np.array(list(P["feats"].columns)))
                log(f"seed {seed} ep {ep+1:4d}  eps {eps:.2f}  val return {m['total_return_pct']:7.2f}%  "
                    f"val sharpe {m['sharpe']:5.2f}  ({time.time()-t0:.0f}s)")
            rows.append(row)
            if progress:
                progress((seed * episodes + ep + 1) / total, f"Seed {seed+1}/{seeds}, episode {ep+1}/{episodes}")

    pd.DataFrame(rows).to_csv(out_dir / "train_log.csv", index=False)
    agent, _ = DQNAgent.load(out_dir / "model.npz")
    summary = {"ticker": ticker, "best_checkpoint": best, "transaction_cost": C.TRANSACTION_COST,
               "trained_seconds": round(time.time() - t0, 1), "periods": {}}
    for name, (a, b) in P["ranges"].items():
        ev = evaluate(agent, env, close, a, b)
        d = P["dates"][a:b + 1]
        prev = np.concatenate([[0], ev["pos"][:-1]])
        trade = np.where(ev["pos"] > prev, "BUY", np.where(ev["pos"] < prev, "SELL", ""))
        pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "close": close[a:b + 1], "position": ev["pos"],
                      "trade": trade, "q_hold": ev["qs"][:, 0], "q_buy": ev["qs"][:, 1], "q_sell": ev["qs"][:, 2],
                      "agent_equity": ev["equity"], "buy_hold_equity": ev["bh_equity"]}
                     ).to_csv(out_dir / f"{name}_backtest.csv", index=False)
        summary["periods"][name] = {"start": str(d[0].date()), "end": str(d[-1].date()), "days": len(d),
                                    "agent": ev["agent"], "buy_and_hold": ev["buy_and_hold"]}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary
