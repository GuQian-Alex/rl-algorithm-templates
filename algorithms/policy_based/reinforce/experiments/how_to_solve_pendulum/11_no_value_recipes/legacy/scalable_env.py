"""Array Pendulum-v1 collector, equations matched to Gymnasium 1.1.1.

This is a new tested environment implementation, not Gymnasium's vector wrapper.
It retains float64 physics, float32 observations/raw Gaussian actions, exact Gym
reset states, clipped executed torques, and the 200-step TimeLimit convention.
NumPy 2.x scalar/action promotion is significant: keep torque terms float32.
"""
import gymnasium as gym
import numpy as np
import torch

HORIZON = 200

class ArrayPendulum:
    def __init__(self, batch):
        if not isinstance(batch, int) or batch <= 0:
            raise ValueError('batch must be a positive integer')
        self.batch = batch
        self.state = None
        self.elapsed_steps = 0
        # One reusable environment obtains each exact upstream reset state;
        # no per-episode environment instances or Python step loops are needed.
        self.reset_env = gym.make('Pendulum-v1')

    def observation(self):
        th, vel = self.state[:, 0], self.state[:, 1]
        return np.stack((np.cos(th), np.sin(th), vel), axis=1).astype(np.float32)

    def reset(self, resets):
        if len(resets) != self.batch:
            raise ValueError('one reset seed required per episode')
        self.state = np.empty((self.batch, 2), dtype=np.float64)
        for i, seed in enumerate(resets):
            self.reset_env.reset(seed=int(seed))
            self.state[i] = self.reset_env.unwrapped.state
        self.elapsed_steps = 0
        return self.observation()

    def step(self, raw_actions):
        if self.state is None or self.elapsed_steps >= HORIZON:
            raise RuntimeError('reset before stepping; no auto-reset after horizon')
        raw_actions = np.asarray(raw_actions)
        if raw_actions.shape != (self.batch, 1) or raw_actions.dtype != np.float32:
            raise ValueError('raw actions must be float32 [batch, 1]')
        th, thdot = self.state[:, 0], self.state[:, 1]
        u = np.clip(raw_actions[:, 0], -2.0, 2.0)
        costs = ((th + np.pi) % (2 * np.pi) - np.pi) ** 2 + 0.1 * thdot**2 + 0.001 * (u**2)
        newthdot = thdot + (3 * 10.0 / (2 * 1.0) * np.sin(th) + 3.0 / (1.0 * 1.0**2) * u) * 0.05
        newthdot = np.clip(newthdot, -8, 8)
        newth = th + newthdot * 0.05
        self.state = np.stack((newth, newthdot), axis=1)
        self.elapsed_steps += 1
        return self.observation(), -costs, False, self.elapsed_steps == HORIZON

    def close(self):
        self.reset_env.close()

class ArrayCollector:
    def __init__(self, batch):
        self.batch = batch
        self.env = ArrayPendulum(batch)

    def collect(self, actor, resets, epsilons, actor_version=0, deterministic=False):
        if epsilons.shape != (self.batch, HORIZON, 1) or epsilons.dtype != np.float32:
            raise ValueError('epsilons must be float32 [batch, 200, 1]')
        observations = np.empty((self.batch, HORIZON, 3), np.float32)
        actions = np.empty((self.batch, HORIZON, 1), np.float32)
        rewards = np.empty((self.batch, HORIZON), np.float64)
        obs = self.env.reset(resets)
        with torch.no_grad():
            for t in range(HORIZON):
                observations[:, t] = obs
                mu = actor.mean(torch.from_numpy(obs))
                raw = mu if deterministic else mu + actor.log_std.exp() * torch.from_numpy(epsilons[:, t].copy())
                a = raw.numpy().copy()
                actions[:, t] = a
                obs, rewards[:, t], terminated, truncated = self.env.step(a)
        return dict(observations=observations, actions=actions, rewards=rewards,
                    terminated=terminated, truncated=truncated, actor_version=actor_version,
                    terminal_observations=obs)

    def close(self):
        self.env.close()
