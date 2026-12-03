"""Behavioral checks for the Walker tuning harness, without long training runs."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
import torch

import core


def source_module():
    spec = importlib.util.spec_from_file_location("walker_update_oracle", core.SOURCE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parameter_snapshot(agent):
    values = {f"policy.{name}": value.detach().clone()
              for name, value in agent.policy.state_dict().items()}
    values["log_std"] = agent.log_std.detach().clone()
    return values


def trajectories():
    """Different episode lengths exercise RTG concatenation and normalization."""
    result = []
    for index, rewards in enumerate(([1.25, -2.0, 3.5], [-0.75])):
        count = len(rewards)
        obs = np.stack([np.linspace(-0.2, 0.3, 24, dtype=np.float32)
                        + np.float32(0.05 * (index + t)) for t in range(count)])
        actions = np.asarray([[0.2, -0.3, 0.5, -0.1],
                              [-0.4, 0.2, -0.1, 0.6],
                              [0.1, 0.8, -0.2, -0.5]][:count], dtype=np.float32)
        result.append({"obs": obs, "actions": actions,
                       "rewards": np.asarray(rewards, dtype=np.float64),
                       "return": float(sum(rewards)), "length": count,
                       "terminated": index == 0, "truncated": index == 1,
                       "env_seed": index})
    return result


class FixedTrajectoryEnv:
    def __init__(self, data):
        self.data = data
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), dtype=np.float32)
        self.episode = -1
        self.index = 0
        self.closed = False

    def reset(self, **kwargs):
        self.episode += 1
        self.index = 0
        return self.data[self.episode]["obs"][0].copy(), {}

    def step(self, action):
        item = self.data[self.episode]
        np.testing.assert_array_equal(action, item["actions"][self.index])
        reward = float(item["rewards"][self.index])
        self.index += 1
        done = self.index == item["length"]
        next_obs = item["obs"][min(self.index, item["length"] - 1)].copy()
        return (next_obs, reward, bool(done and item["terminated"]),
                bool(done and item["truncated"]), {})

    def close(self):
        self.closed = True


class ShortEnv:
    """A seeded, two-step environment whose rewards depend on sampled actions."""
    def __init__(self, resets):
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), dtype=np.float32)
        self.resets = resets
        self.closed = False

    def reset(self, *, seed=None, **kwargs):
        self.resets.append(seed)
        self.index = 0
        self.base = np.float32((int(seed or 0) % 31) / 31.0)
        return np.full(24, self.base, dtype=np.float32), {}

    def step(self, action):
        self.index += 1
        observation = np.full(24, self.base + 0.01 * self.index, dtype=np.float32)
        reward = 1.0 - 0.05 * float(np.square(np.asarray(action)).sum())
        return observation, reward, self.index == 2, False, {}

    def close(self):
        self.closed = True


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self):
        return {**core.DEFAULT_CONFIG, "batch_num": 2}

    def task(self, folder, target_steps=4, **overrides):
        return {"folder": str(folder), "config": self.config(), "seed": 101,
                "target_steps": target_steps, "validation_interval": 4,
                "validation_seeds": [50000, 50001], "deadline": time.time() + 60,
                "early_stop": False, **overrides}

    def assert_parameters_equal(self, first, second, *, exact=True):
        left, right = parameter_snapshot(first), parameter_snapshot(second)
        self.assertEqual(left.keys(), right.keys())
        for name in left:
            with self.subTest(parameter=name):
                torch.testing.assert_close(left[name], right[name],
                                           rtol=0 if exact else 1e-6,
                                           atol=0 if exact else 1e-7)

    def assert_nested_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        elif isinstance(first, np.ndarray):
            np.testing.assert_array_equal(first, second)
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_nested_equal(first[key], second[key])
        elif isinstance(first, (tuple, list)):
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(first, second)

    def test_full_update_matches_actual_original_train(self):
        config = self.config()
        reference = core.make_agent(config, 303)
        actual = core.make_agent(config, 303)
        data = trajectories()
        original = source_module()
        env = FixedTrajectoryEnv(data)
        actions = [action.copy() for trajectory in data for action in trajectory["actions"]]
        with mock.patch.object(original.gym, "make", return_value=env), \
             mock.patch.object(original, "network", return_value=reference.policy), \
             mock.patch.object(original, "Parameter", return_value=reference.log_std), \
             mock.patch.object(original, "get_action", side_effect=actions), \
             contextlib.redirect_stdout(io.StringIO()):
            original.train(epochs=1, batch_num=config["batch_num"], lr=config["lr"],
                           hidden_size=config["hidden_size"])
        result = core.update(actual, data)
        self.assertTrue(env.closed)
        self.assertEqual(env.episode, 1)
        self.assertEqual(result["steps"], 4)
        self.assertEqual(result["episodes"], 2)
        self.assert_parameters_equal(reference, actual, exact=False)
        np.testing.assert_array_equal(original.reward_to_go([1.25, -2.0, 3.5]),
                                      [2.75, 1.5, 3.5])

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        resets = []
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(core.gym, "make", side_effect=lambda *a, **kw: ShortEnv(resets)):
            root = Path(directory)
            continuous = core.train_trial(self.task(root / "continuous", 8))
            first = core.train_trial(self.task(root / "resumed", 4))
            resumed = core.train_trial(self.task(root / "resumed", 8))
            self.assertEqual(first["steps"], 4)
            self.assertEqual(continuous["steps"], resumed["steps"])
            self.assertEqual(continuous["epoch"], resumed["epoch"])
            left, left_state = core.load_checkpoint(root / "continuous" / "last.pt")
            right, right_state = core.load_checkpoint(root / "resumed" / "last.pt")
            self.assert_parameters_equal(left, right)
            self.assert_nested_equal(left.optimizer.state_dict(), right.optimizer.state_dict())
            self.assert_nested_equal(left_state["torch_rng_state"], right_state["torch_rng_state"])
            self.assertEqual(resumed["status"], "complete")

    def test_evaluation_preserves_rng_and_is_reproducible(self):
        resets = []
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(core.gym, "make", side_effect=lambda *a, **kw: ShortEnv(resets)):
            folder = Path(directory) / "trial"
            core.train_trial(self.task(folder))
            checkpoint = folder / "last.pt"
            torch.manual_seed(923)
            np.random.seed(456)
            random.seed(789)
            expected_torch = torch.get_rng_state().clone()
            expected_numpy = np.random.get_state()
            expected_python = random.getstate()
            for deterministic in (False, True):
                first = core.evaluate_checkpoint(checkpoint, [60000, 60001], deterministic=deterministic)
                second = core.evaluate_checkpoint(checkpoint, [60000, 60001], deterministic=deterministic)
                self.assertEqual(first["returns"], second["returns"])
                self.assertEqual(first["lengths"], [2, 2])
                self.assertTrue(torch.equal(torch.get_rng_state(), expected_torch))
                self.assert_nested_equal(np.random.get_state(), expected_numpy)
                self.assertEqual(random.getstate(), expected_python)

    def test_nonfinite_gradient_stops_without_update(self):
        agent = core.make_agent(self.config(), 101)
        before = parameter_snapshot(agent)
        data = trajectories()
        data[0]["rewards"][0] = np.nan
        with self.assertRaises((ValueError, RuntimeError, FloatingPointError)):
            core.update(agent, data)
        for key, value in parameter_snapshot(agent).items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_deadline_before_training_does_not_update(self):
        resets = []
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(core.gym, "make", side_effect=lambda *a, **kw: ShortEnv(resets)):
            folder = Path(directory) / "expired"
            summary = core.train_trial(self.task(folder, deadline=time.time() - 1))
            self.assertEqual(summary["status"], "deadline")
            self.assertEqual(summary["steps"], 0)
            self.assertEqual(summary["epoch"], 0)
            self.assertTrue((folder / "trial.json").exists())

    def test_interrupted_batch_is_discarded_and_replayed_exactly(self):
        resets = []
        original_collect = core.collect_episode
        calls = 0

        def interrupt_second_episode(agent, env, seed, deterministic=False, *args, **kwargs):
            nonlocal calls
            if not deterministic:
                calls += 1
                if calls == 2:
                    # An interrupted episode has already consumed action RNG.
                    torch.rand(17)
                    raise core.DeadlineReached(steps=1)
            return original_collect(agent, env, seed, deterministic, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(core.gym, "make", side_effect=lambda *a, **kw: ShortEnv(resets)):
            root = Path(directory)
            with mock.patch.object(core, "collect_episode", side_effect=interrupt_second_episode):
                stopped = core.train_trial(self.task(root / "interrupted"))
            self.assertEqual(stopped["status"], "deadline")
            self.assertEqual(stopped["steps"], 0)
            self.assertEqual(stopped["epoch"], 0)
            self.assertEqual(stopped["wasted_steps"], 3)
            self.assertEqual(stopped["wasted_episodes"], 1)
            before, _ = core.load_checkpoint(root / "interrupted" / "last.pt")
            self.assert_parameters_equal(before, core.make_agent(self.config(), 101))
            core.train_trial(self.task(root / "interrupted"))
            core.train_trial(self.task(root / "fresh"))
            resumed, resumed_state = core.load_checkpoint(root / "interrupted" / "last.pt")
            fresh, fresh_state = core.load_checkpoint(root / "fresh" / "last.pt")
            self.assert_parameters_equal(resumed, fresh)
            self.assert_nested_equal(resumed.optimizer.state_dict(), fresh.optimizer.state_dict())
            self.assert_nested_equal(resumed_state["torch_rng_state"], fresh_state["torch_rng_state"])

    def test_existing_stop_file_prevents_training(self):
        resets = []
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(core.gym, "make", side_effect=lambda *a, **kw: ShortEnv(resets)):
            root = Path(directory)
            stop_file = root / "STOP"
            stop_file.write_text("Another trial reached the validation target.\n")
            result = core.train_trial(self.task(root / "stopped", stop_file=str(stop_file)))
            self.assertEqual(result["status"], "deadline")
            self.assertEqual(result["stop_reason"], "external_stop")
            self.assertEqual(result["steps"], 0)
            self.assertEqual(resets, [])

    def test_failed_trial_keeps_error_record(self):
        resets = []
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(core.gym, "make", side_effect=lambda *a, **kw: ShortEnv(resets)), \
             mock.patch.object(core, "update", side_effect=FloatingPointError("intentional test fault")):
            folder = Path(directory) / "failed"
            result = core.train_trial(self.task(folder))
            self.assertEqual(result["status"], "failed")
            self.assertIn("intentional test fault", (folder / "error.txt").read_text())
            summary = json.loads((folder / "trial.json").read_text())
            self.assertEqual(summary["status"], "failed")

    def test_training_and_validation_environment_seeds_are_disjoint(self):
        resets = []
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(core.gym, "make", side_effect=lambda *a, **kw: ShortEnv(resets)):
            folder = Path(directory) / "seeds"
            core.train_trial(self.task(folder, 8))
        evaluation = {50000, 50001}
        training = [seed for seed in resets if seed not in evaluation]
        self.assertEqual(len(training), 4)
        self.assertEqual(len(set(training)), 4)
        self.assertTrue(evaluation.issubset(set(resets)))
        self.assertTrue(evaluation.isdisjoint(training))


if __name__ == "__main__":
    unittest.main()
