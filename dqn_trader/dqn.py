"""Double DQN written from scratch in NumPy (no PyTorch needed).

Pieces:
  * MLP Q-network with ReLU layers, trained with Huber loss and Adam
  * Experience replay buffer (this is what makes DQN off-policy)
  * Target network, copied from the online network every TARGET_SYNC steps
  * Double DQN target: the online net picks the next action, the target net scores it
"""
import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for i, o in zip(sizes[:-1], sizes[1:]):
            self.W.append((rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32))
            self.b.append(np.zeros(o, dtype=np.float32))

    def forward(self, x, keep=False):
        acts = [x]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if k < len(self.W) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return (x, acts) if keep else x

    def backward(self, acts, grad_out):
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        g = grad_out
        for k in reversed(range(len(self.W))):
            gW[k] = acts[k].T @ g
            gb[k] = g.sum(0)
            if k > 0:
                g = (g @ self.W[k].T) * (acts[k] > 0)
        return gW, gb

    def params(self):
        return self.W + self.b

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


class ReplayBuffer:
    def __init__(self, cap, n_features, rng):
        self.s = np.zeros((cap, n_features), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.s2 = np.zeros((cap, n_features), np.float32)
        self.d = np.zeros(cap, np.float32)
        self.cap, self.i, self.full, self.rng = cap, 0, False, rng

    def add(self, s, a, r, s2, d):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i], self.d[self.i] = s, a, r, s2, d
        self.i = (self.i + 1) % self.cap
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, n):
        idx = self.rng.integers(0, len(self), n)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


class DQNAgent:
    def __init__(self, n_features, n_actions, hidden, lr, gamma, seed=0):
        self.rng = np.random.default_rng(seed)
        sizes = [n_features, *hidden, n_actions]
        self.q = MLP(sizes, self.rng)
        self.q_target = MLP(sizes, self.rng)
        self.q_target.copy_from(self.q)
        self.opt = Adam(self.q.params(), lr)
        self.gamma, self.n_actions = gamma, n_actions

    def act(self, s, eps=0.0):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q.forward(s[None])[0]))

    def q_values(self, states):
        return self.q.forward(states.astype(np.float32))

    def learn(self, batch):
        s, a, r, s2, d = batch
        q, acts = self.q.forward(s, keep=True)
        a_star = np.argmax(self.q.forward(s2), axis=1)                 # online picks
        q_next = self.q_target.forward(s2)[np.arange(len(a)), a_star]  # target scores
        y = r + self.gamma * (1 - d) * q_next
        err = q[np.arange(len(a)), a] - y
        g_err = np.clip(err, -1, 1) / len(a)                            # Huber gradient
        grad = np.zeros_like(q)
        grad[np.arange(len(a)), a] = g_err
        gW, gb = self.q.backward(acts, grad)
        self.opt.step(self.q.params(), gW + gb)
        return float(np.mean(np.where(np.abs(err) < 1, 0.5 * err ** 2, np.abs(err) - 0.5)))

    def sync_target(self):
        self.q_target.copy_from(self.q)

    def save(self, path, **extra):
        arrs = {f"W{i}": w for i, w in enumerate(self.q.W)}
        arrs.update({f"b{i}": b for i, b in enumerate(self.q.b)})
        np.savez(path, n_layers=len(self.q.W), **arrs, **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        n = int(z["n_layers"])
        W = [z[f"W{i}"] for i in range(n)]
        b = [z[f"b{i}"] for i in range(n)]
        agent = cls(W[0].shape[0], W[-1].shape[1], [w.shape[1] for w in W[:-1]], 1e-3, 0.95)
        agent.q.W, agent.q.b = W, b
        agent.sync_target()
        return agent, z
