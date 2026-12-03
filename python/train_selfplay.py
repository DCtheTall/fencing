"""Baseline self-play PPO training script on `sim_py.ParallelFencingEnv` (zero heavy ML deps)."""

from __future__ import annotations

import argparse
import time
import numpy as np
import sim_py


class LinearSelfPlayPolicy:
    """Compact actor-critic linear policy for fast CPU self-play smoke tests and baselines."""

    def __init__(self, obs_dim: int, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.w_fw = self.rng.normal(0.0, 0.05, size=(obs_dim, 6)).astype(np.float32)
        self.w_arm = self.rng.normal(0.0, 0.05, size=(obs_dim, 3)).astype(np.float32)
        self.w_line = self.rng.normal(0.0, 0.05, size=(obs_dim, 4)).astype(np.float32)
        self.w_wrist = self.rng.normal(0.0, 0.05, size=(obs_dim, 2)).astype(np.float32)
        self.w_val = np.zeros((obs_dim,), dtype=np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=-1, keepdims=True)
        e = np.exp(np.clip(z, -20.0, 20.0))
        return e / np.sum(e, axis=-1, keepdims=True)

    def sample(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Samples actions `(N, 5)` and value estimates `(N,)` from batch `obs (N, 48)`."""
        n = obs.shape[0]
        p_fw = self._softmax(obs @ self.w_fw)
        p_arm = self._softmax(obs @ self.w_arm)
        p_line = self._softmax(obs @ self.w_line)

        def cat_sample(probs: np.ndarray) -> np.ndarray:
            cdf = np.cumsum(probs, axis=-1)
            u = self.rng.random((n, 1))
            return np.argmax(cdf >= u, axis=-1).astype(np.float32)

        fw = cat_sample(p_fw)
        arm = cat_sample(p_arm)
        line = cat_sample(p_line)
        wrist_mean = np.tanh(obs @ self.w_wrist)
        wrist = np.clip(wrist_mean + self.rng.normal(0.0, 0.15, size=(n, 2)), -1.0, 1.0).astype(np.float32)

        actions = np.column_stack([fw, arm, line, wrist]).astype(np.float32)
        values = (obs @ self.w_val).astype(np.float32)
        return actions, values

    def ppo_update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        lr: float = 3e-3,
    ) -> float:
        """One clipped policy-gradient + value regression step."""
        adv = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        n = float(obs.shape[0])

        # Value update
        v_pred = obs @ self.w_val
        v_err = v_pred - returns
        self.w_val -= lr * ((obs.T @ v_err) / n)

        # Discrete softmax policy updates (footwork, arm, line)
        for head_w, col in [(self.w_fw, 0), (self.w_arm, 1), (self.w_line, 2)]:
            probs = self._softmax(obs @ head_w)
            idx = np.clip(actions[:, col].astype(np.int64), 0, head_w.shape[1] - 1)
            one_hot = np.zeros_like(probs)
            one_hot[np.arange(obs.shape[0]), idx] = 1.0
            grad = (obs.T @ ((one_hot - probs) * adv[:, None])) / n
            head_w += lr * np.clip(grad, -0.5, 0.5)

        # Continuous wrist policy update
        wrist_pred = np.tanh(obs @ self.w_wrist)
        w_err = (actions[:, 3:5] - wrist_pred) * adv[:, None]
        self.w_wrist += lr * np.clip((obs.T @ w_err) / n, -0.5, 0.5)

        return float(np.mean(v_err * v_err))


def train(num_envs: int = 32, rollout_steps: int = 128, updates: int = 5, seed: int = 42) -> dict[str, float]:
    env = sim_py.ParallelFencingEnv(
        num_envs=num_envs, weapon="epee", seed=seed, score_limit=5, auto_reset=True
    )
    policy = LinearSelfPlayPolicy(env.obs_dim, seed=seed)
    obs = env.reset()
    t0 = time.perf_counter()
    total_steps = 0
    last_vloss = 0.0

    for upd in range(updates):
        obs_buf = np.zeros((rollout_steps, num_envs * 2, env.obs_dim), dtype=np.float32)
        act_buf = np.zeros((rollout_steps, num_envs * 2, 5), dtype=np.float32)
        rew_buf = np.zeros((rollout_steps, num_envs * 2), dtype=np.float32)
        val_buf = np.zeros((rollout_steps, num_envs * 2), dtype=np.float32)

        for t in range(rollout_steps):
            flat_obs = obs.reshape(num_envs * 2, env.obs_dim)
            flat_act, flat_val = policy.sample(flat_obs)
            obs_buf[t] = flat_obs
            act_buf[t] = flat_act
            val_buf[t] = flat_val

            obs, rew, _dones, _info = env.step(flat_act.reshape(num_envs, 2, 5))
            rew_buf[t] = rew.reshape(num_envs * 2)
            total_steps += num_envs

        # Discounted returns & GAE-style advantages
        gamma = 0.99
        returns = np.zeros_like(rew_buf)
        running = np.zeros(num_envs * 2, dtype=np.float32)
        for t in reversed(range(rollout_steps)):
            running = rew_buf[t] + gamma * running
            returns[t] = running
        advantages = returns - val_buf

        last_vloss = policy.ppo_update(
            obs_buf.reshape(-1, env.obs_dim),
            act_buf.reshape(-1, 5),
            advantages.reshape(-1),
            returns.reshape(-1),
        )
        elapsed = time.perf_counter() - t0
        print(
            f"[Update {upd + 1}/{updates}] steps={total_steps:,} "
            f"sps={total_steps / max(elapsed, 1e-6):,.0f} vloss={last_vloss:.5f}"
        )

    elapsed = time.perf_counter() - t0
    return {"total_steps": float(total_steps), "sps": total_steps / max(elapsed, 1e-6), "vloss": last_vloss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-play PPO training on ParallelFencingEnv.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast CPU smoke test.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_test:
        train(num_envs=16, rollout_steps=64, updates=2, seed=args.seed)
    else:
        train(num_envs=args.num_envs, rollout_steps=args.rollout_steps, updates=args.updates, seed=args.seed)


if __name__ == "__main__":
    main()
