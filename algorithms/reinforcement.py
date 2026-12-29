"""Reinforcement learning.

Q-Learning and SARSA are short textbook update rules with no standard library; they are written here.
DQN, PPO and Actor-Critic (A2C) come from Stable-Baselines3 on Gymnasium environments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SEED, DataError, Param, library, register

# S start, G goal, H hole (episode ends), C cliff (big penalty, back to start), # wall, . free
GRIDS = {
    "frozen-lake": ["S...", ".H.H", "...H", "H..G"],
    "frozen-lake-slippery": ["S...", ".H.H", "...H", "H..G"],
    "gridworld": ["S....#", ".##...", "...H..", ".H...#", "...#..", ".....G"],
    "cliff-walking": ["............", "............", "............", "SCCCCCCCCCCG"],
}
ARROWS = ["↑", "→", "↓", "←"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ENVIRONMENTS = tuple(GRIDS)
DEEP_ENVIRONMENTS = ("CartPole-v1", "Acrobot-v1", *GRIDS)


class Grid:
    def __init__(self, rows: list[str], slip: float = 0.0, name: str = "grid"):
        rows = [r.strip().upper().replace("F", ".") for r in rows if r.strip()]
        if not rows or len({len(r) for r in rows}) != 1:
            raise DataError("The grid map needs rows of equal length, for example:  S..H / .#.. / ...G")
        text = "".join(rows)
        if set(text) - set("SGHC#."):
            raise DataError("A grid map may only use S (start), G (goal), H (hole), C (cliff), # (wall) and . (free).")
        if text.count("S") != 1 or "G" not in text:
            raise DataError("A grid map needs exactly one S and at least one G.")
        self.map, self.h, self.w, self.slip, self.name = rows, len(rows), len(rows[0]), slip, name
        self.n = self.h * self.w
        self.start = text.index("S")
        self.cliff = "C" in text
        self.max_steps = 4 * self.n + 20
        seen, todo = {self.start}, [self.start]
        while todo:
            s = todo.pop()
            for a in range(4):
                t = self._to(s, a)
                if t not in seen and self.cell(t) not in "HC":
                    seen.add(t)
                    todo.append(t)
        if not any(self.cell(s) == "G" for s in seen):
            raise DataError("No goal can be reached from the start on this map.")

    def cell(self, s):
        return self.map[s // self.w][s % self.w]

    def _to(self, s, a):
        r, c = s // self.w + MOVES[a][0], s % self.w + MOVES[a][1]
        if not (0 <= r < self.h and 0 <= c < self.w) or self.map[r][c] == "#":
            return s
        return r * self.w + c

    def step(self, s, a, rng):
        """Returns (next state, reward, finished)."""
        if self.slip and rng.rand() < self.slip:
            a = (a + rng.choice([1, 3])) % 4
        t = self._to(s, a)
        kind = self.cell(t)
        if kind == "G":
            return t, 1.0, True
        if kind == "H":
            return t, -1.0, True
        if kind == "C":
            return self.start, -1.0, False
        return t, -0.01, False


def load_grid(ctx) -> Grid:
    path = ctx.files.get("map")
    if path:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            rows = f.read().replace(",", "").replace(" ", "").splitlines()
        if len("".join(rows)) > 2500:
            raise DataError("The grid map may have up to 2,500 cells.")
        return Grid(rows, 0.0, "your map")
    name = ctx.opt("environment")
    return Grid(GRIDS[name], 0.2 if name.endswith("slippery") else 0.0, name)


def greedy_episodes(env: Grid, Q, episodes=200):
    rng = np.random.RandomState(SEED + 1)
    wins, totals, steps = 0, [], []
    for _ in range(episodes):
        s, total, t = env.start, 0.0, 0
        for t in range(1, env.max_steps + 1):
            s, r, done = env.step(s, int(np.argmax(Q[s])), rng)
            total += r
            if done:
                wins += env.cell(s) == "G"
                break
        totals.append(total)
        steps.append(t)
    return wins / episodes, float(np.mean(totals)), float(np.mean(steps))


def learn_table(ctx, env: Grid, on_policy: bool):
    episodes, alpha, gamma = ctx.opt("episodes"), ctx.opt("alpha"), ctx.opt("gamma")
    rng = np.random.RandomState(SEED)
    Q = np.zeros((env.n, 4))
    returns = np.zeros(episodes)

    def choose(s, eps):
        if rng.rand() < eps:
            return rng.randint(4)
        best = np.flatnonzero(Q[s] == Q[s].max())
        return int(best[rng.randint(len(best))])

    for e in range(episodes):
        eps = max(0.05, 1.0 - e / (0.6 * episodes))
        s, total = env.start, 0.0
        a = choose(s, eps)
        for _ in range(env.max_steps):
            s2, r, done = env.step(s, a, rng)
            total += r
            a2 = choose(s2, eps)
            # SARSA learns from the move it will actually make; Q-Learning from the best possible one
            future = 0.0 if done else gamma * (Q[s2, a2] if on_policy else Q[s2].max())
            Q[s, a] += alpha * (r + future - Q[s, a])
            if done:
                break
            s, a = s2, a2
        returns[e] = total
        if e % max(1, episodes // 50) == 0:
            ctx.progress(0.1 + 0.7 * e / episodes, f"Episode {e:,} of {episodes:,}")
    return Q, returns


def moving_average(values, window):
    c = np.cumsum(np.insert(values, 0, 0.0))
    return (c[window:] - c[:-window]) / window


def report_table(ctx, env: Grid, Q, returns):
    success, reward, steps = greedy_episodes(env, Q)
    ctx.metric("Success rate", success, "share of 200 test episodes that reach the goal")
    ctx.metric("Average reward (test)", reward)
    ctx.metric("Average steps (test)", steps)
    ctx.metric("Training episodes", int(len(returns)))
    window = max(1, len(returns) // 50)
    avg = moving_average(returns, window)
    ctx.lines("Reward while learning (running average)", {"reward": zip(range(window, len(returns) + 1), avg)},
              "episode", "reward")
    grid = []
    for r in range(env.h):
        row = {}
        for c in range(env.w):
            s = r * env.w + c
            kind = env.cell(s)
            row[f"col {c + 1}"] = {"G": "goal", "H": "hole", "C": "cliff", "#": "wall"}.get(
                kind, ARROWS[int(np.argmax(Q[s]))] if np.any(Q[s]) else "·")
        grid.append(row)
    policy = pd.DataFrame(grid)
    ctx.table("The learned policy (best move in each cell)", policy, rows=50)
    ctx.save_csv("policy.csv", policy)
    ctx.save_csv("q_table.csv", pd.DataFrame(
        [(s // env.w, s % env.w, *Q[s]) for s in range(env.n)], columns=["row", "column", "up", "right", "down", "left"]))
    ctx.note(f"Environment: {env.name}, {env.h} x {env.w} cells.")


TABULAR = (Param("environment", "Built-in environment", "frozen-lake", "choice", ENVIRONMENTS),
           Param("episodes", "Training episodes", 3000, "int", low=100, high=200000),
           Param("alpha", "Learning rate", 0.2, "float", low=0.001, high=1),
           Param("gamma", "Discount of future reward", 0.99, "float", low=0.5, high=1))


@register("q_learning", "Q-Learning", "Reinforcement learning", "environment", params=TABULAR, files=("map?",),
          note="Learns the value of each move in each cell. ManKas's own code.")
def q_learning(ctx):
    env = load_grid(ctx)
    report_table(ctx, env, *learn_table(ctx, env, on_policy=False))


@register("sarsa", "SARSA", "Reinforcement learning", "environment", params=TABULAR, files=("map?",),
          note="Like Q-Learning, but learns the value of the policy it follows, so it is more careful. "
               "ManKas's own code.")
def sarsa(ctx):
    env = load_grid(ctx)
    report_table(ctx, env, *learn_table(ctx, env, on_policy=True))


# ------------------------------------------------------------------ deep reinforcement learning
def make_env(ctx):
    import gymnasium as gym
    name = ctx.opt("environment")
    if not ctx.files.get("map") and name not in GRIDS:
        return lambda: gym.make(name), name
    grid = load_grid(ctx)

    class GridEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(0.0, 1.0, (grid.n,), np.float32)
            self.action_space = gym.spaces.Discrete(4)
            self.rng = np.random.RandomState(SEED)

        def _obs(self):
            o = np.zeros(grid.n, np.float32)
            o[self.s] = 1
            return o

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self.rng = np.random.RandomState(seed)
            self.s, self.t = grid.start, 0
            return self._obs(), {}

        def step(self, action):
            self.s, r, done = grid.step(self.s, int(action), self.rng)
            self.t += 1
            return self._obs(), r, done, self.t >= grid.max_steps and not done, {}

    return GridEnv, grid.name


def deep_rl(ctx, label):
    library("gymnasium", label)
    library("stable_baselines3", label)
    import stable_baselines3 as sb3
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.monitor import Monitor
    build, name = make_env(ctx)
    env = Monitor(build())
    steps = ctx.opt("steps")
    # Stable-Baselines3 advises the CPU for PPO and A2C with small networks, so Auto keeps them there
    where = "cpu"
    if label == "DQN" or ctx.device_mode == "gpu":
        where = ctx.torch_device(library("torch", label))

    class Report(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 1000 < 16:
                ctx.progress(0.1 + 0.7 * min(1, self.num_timesteps / steps),
                             f"Step {self.num_timesteps:,} of {steps:,}")
            return True

    if label == "DQN":
        model = sb3.DQN("MlpPolicy", env, seed=SEED, learning_rate=1e-3, buffer_size=min(steps, 100_000),
                        learning_starts=min(1000, steps // 10), batch_size=64, gamma=0.99, train_freq=4,
                        target_update_interval=500, exploration_fraction=0.3, exploration_final_eps=0.05,
                        policy_kwargs={"net_arch": [128, 128]}, device=where)
    elif label == "PPO":
        model = sb3.PPO("MlpPolicy", env, seed=SEED, n_steps=1024, batch_size=64, learning_rate=3e-4, device=where)
    else:
        model = sb3.A2C("MlpPolicy", env, seed=SEED, learning_rate=7e-4, n_steps=8, use_rms_prop=True, device=where)
    model.learn(total_timesteps=steps, callback=Report())
    ctx.progress(0.85, "Testing the learned policy")
    mean, std = evaluate_policy(model, Monitor(build()), n_eval_episodes=20, deterministic=True)
    test = Monitor(build())
    test.action_space.seed(SEED)
    random_returns = []
    for i in range(20):
        test.reset(seed=SEED + i)
        total, done = 0.0, False
        while not done:
            _, r, ended, cut, _ = test.step(test.action_space.sample())
            total += r
            done = ended or cut
        random_returns.append(total)
    ctx.metric("Average reward", float(mean), "over 20 test episodes")
    ctx.metric("Reward spread", float(std))
    ctx.metric("Average reward of random moves", float(np.mean(random_returns)), "a learned policy should beat this")
    ctx.metric("Training steps", int(steps))
    history = env.get_episode_rewards()
    if history:
        window = max(1, len(history) // 50)
        ctx.lines("Reward while learning (running average)",
                  {"reward": zip(range(window, len(history) + 1), moving_average(np.array(history), window))},
                  "episode", "reward")
        ctx.save_csv("training_rewards.csv", pd.DataFrame({"episode": range(1, len(history) + 1), "reward": history}))
    model.save(ctx.path("model.zip"))
    ctx.note(f"Environment: {name}.")


def deep(id, name, label, note):
    params = (Param("environment", "Built-in environment", "CartPole-v1", "choice", DEEP_ENVIRONMENTS),
              Param("steps", "Training steps", 50000, "int", low=1000, high=5_000_000))

    @register(id, name, "Reinforcement learning", "environment", params=params, files=("map?",),
              libs=("torch", "gymnasium", "stable_baselines3"), note=note)
    def fn(ctx):
        deep_rl(ctx, label)


deep("dqn", "DQN (Deep Q-Network)", "DQN", "A neural network learns the value of each move (Stable-Baselines3).")
deep("ppo", "PPO", "PPO", "Improves the policy in small, safe steps (Stable-Baselines3).")
deep("actor_critic", "Actor-Critic (A2C)", "A2C",
     "An actor chooses moves and a critic judges them: Advantage Actor-Critic (Stable-Baselines3).")
