"""Instrument the original BipedalWalker REINFORCE without changing its update.

Only lr, complete episodes per batch, hidden sizes and initial std are tuned.
Training uses raw Gaussian actions, undiscounted reward-to-go, and one Adam
step per complete batch. Validation uses mean actions and isolated RNG state.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
import types

import gymnasium as gym
import numpy as np
import torch


SOURCE_FILE = Path(__file__).resolve().parent.parent / "BipedalWalker-v3.py"
ENV_NAME = "BipedalWalker-v3"
DEFAULT_CONFIG = {
    "lr": 0.001, "batch_num": 20, "hidden_size": [64, 64], "init_std": 1.0,
}
TRAIN_FIELDS = [
    "steps", "epoch", "episodes", "return_mean", "return_std", "length_mean",
    "loss", "grad_norm", "std_0", "std_1", "std_2", "std_3",
    "action_oob_fraction", "train_seconds", "wall_seconds",
]


@lru_cache(maxsize=1)
def load_source():
    module = types.ModuleType("bipedalwalker_teaching_source")
    module.__file__ = str(SOURCE_FILE)
    exec(compile(SOURCE_FILE.read_text(), str(SOURCE_FILE), "exec"), module.__dict__)
    return module


def source_hash():
    return hashlib.sha256(SOURCE_FILE.read_bytes()).hexdigest()


def normalize_config(config=None):
    supplied = dict(config or {})
    unknown = set(supplied) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unsupported hyperparameters: {sorted(unknown)}")
    result = {**DEFAULT_CONFIG, **supplied}
    result["hidden_size"] = list(result["hidden_size"])
    if not result["hidden_size"] or any(type(n) is not int or n <= 0 for n in result["hidden_size"]):
        raise ValueError("hidden_size must contain positive integers")
    if type(result["batch_num"]) is not int or result["batch_num"] <= 0:
        raise ValueError("batch_num must be a positive integer")
    for name in ("lr", "init_std"):
        result[name] = float(result[name])
        if not math.isfinite(result[name]) or result[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    return result


@dataclass
class Agent:
    policy: torch.nn.Module
    log_std: torch.nn.Parameter
    optimizer: torch.optim.Optimizer
    config: dict
    seed: int


def make_agent(config=None, seed=0):
    config = normalize_config(config)
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    source = load_source()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        policy = source.network([24] + config["hidden_size"] + [4])
        log_std = torch.nn.Parameter(torch.full((4,), math.log(config["init_std"])))
    optimizer = source.Adam(list(policy.parameters()) + [log_std], lr=config["lr"])
    return Agent(policy, log_std, optimizer, config, seed)


def episode_seed(seed, episode):
    """Replayable, unique training seeds, outside the reserved uint32 eval range."""
    seed, episode = int(seed), int(episode)
    if not 0 <= seed < 2**32 or not 0 <= episode < 2**32:
        raise ValueError("Training seed and episode index must be in [0, 2**32)")
    return (seed + 1) * 2**32 + episode


def action_seed(seed):
    return int(np.random.SeedSequence([20261117, int(seed), 2]).generate_state(1)[0])


class DeadlineReached(RuntimeError):
    def __init__(self, steps=0, reason="deadline"):
        super().__init__(reason)
        self.steps = int(steps)
        self.reason = reason


def check_stop(deadline=None, stop_file=None, steps=0):
    if stop_file is not None and Path(stop_file).exists():
        raise DeadlineReached(steps, "external_stop")
    if deadline is not None and time.time() >= deadline:
        raise DeadlineReached(steps)


def _finite(tensors, label):
    if not all(t is not None and bool(torch.isfinite(t).all()) for t in tensors):
        raise FloatingPointError(f"Non-finite or missing {label}")


@torch.no_grad()
def collect_episode(agent, env, env_seed, deterministic=False, deadline=None, stop_file=None):
    check_stop(deadline, stop_file)
    obs, _ = env.reset(seed=int(env_seed))
    rows = {key: [] for key in ("obs", "actions", "rewards")}
    source = load_source()
    try:
        while True:
            check_stop(deadline, stop_file, len(rows["rewards"]))
            observation = torch.as_tensor(obs, dtype=torch.float32)
            action = (agent.policy(observation).cpu().numpy() if deterministic else
                      source.get_action(agent.policy, observation, agent.log_std.exp()))
            if not np.isfinite(action).all():
                raise FloatingPointError("Non-finite action")
            next_obs, reward, terminated, truncated, _ = env.step(action)
            if not np.isfinite(reward) or not np.isfinite(next_obs).all():
                raise FloatingPointError("Non-finite environment reward or observation")
            rows["obs"].append(obs)
            rows["actions"].append(action)
            rows["rewards"].append(reward)
            obs = next_obs
            if terminated or truncated:
                break
    except Exception as error:
        if not isinstance(error, DeadlineReached):
            error.steps = len(rows["rewards"])
        raise
    result = {key: np.asarray(value) for key, value in rows.items()}
    result.update({"return": float(sum(rows["rewards"])), "length": len(rows["rewards"]),
                   "terminated": bool(terminated), "truncated": bool(truncated),
                   "env_seed": int(env_seed)})
    return result


def update(agent, trajectories):
    """Exactly one original Adam update, over complete and separate episodes."""
    if len(trajectories) != agent.config["batch_num"]:
        raise ValueError("A complete batch of episodes is required")
    if any(not (row["terminated"] or row["truncated"]) or row["length"] <= 0
           for row in trajectories):
        raise ValueError("Partial or empty trajectories cannot be used for an update")
    source = load_source()
    observations = torch.as_tensor(np.concatenate([r["obs"] for r in trajectories]), dtype=torch.float32)
    actions_array = np.concatenate([r["actions"] for r in trajectories])
    actions = torch.as_tensor(actions_array, dtype=torch.float32)
    returns = []
    for row in trajectories:
        returns.extend(source.reward_to_go(row["rewards"]).tolist())
    returns = torch.as_tensor(returns, dtype=torch.float32)
    logprob = source.get_distribution(agent.policy, observations, agent.log_std.exp()).log_prob(actions).sum(-1)
    if logprob.shape != returns.shape:
        raise ValueError("Log probabilities and reward-to-go must have matching shapes")
    loss = -(logprob * returns).sum() / agent.config["batch_num"]
    _finite([loss], "loss")
    agent.optimizer.zero_grad()
    loss.backward()
    parameters = list(agent.policy.parameters()) + [agent.log_std]
    _finite([parameter.grad for parameter in parameters], "gradients")
    grad_norm = torch.linalg.vector_norm(torch.cat([p.grad.detach().flatten() for p in parameters])).item()
    if not math.isfinite(grad_norm):
        raise FloatingPointError("Non-finite gradient norm")
    agent.optimizer.step()
    _finite(parameters, "parameters")
    std = agent.log_std.detach().exp()
    _finite([std], "standard deviations")
    if not bool((std > 0).all()):
        raise FloatingPointError("Standard deviation underflowed to zero")
    rewards = np.asarray([r["return"] for r in trajectories], dtype=np.float64)
    lengths = np.asarray([r["length"] for r in trajectories])
    metrics = {"loss": float(loss.item()), "grad_norm": grad_norm,
               "return_mean": float(rewards.mean()), "return_std": float(rewards.std()),
               "length_mean": float(lengths.mean()), "steps": int(lengths.sum()),
               "episodes": len(trajectories),
               "action_oob_fraction": float(np.any(np.abs(actions_array) > 1, axis=-1).mean())}
    metrics.update({f"std_{index}": float(value) for index, value in enumerate(std.tolist())})
    return metrics


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, agent, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload.update({"checkpoint_version": 1, "config": agent.config, "seed": agent.seed,
                    "env_name": ENV_NAME, "source_sha256": source_hash(),
                    "policy_state": agent.policy.state_dict(), "log_std": agent.log_std.detach().clone(),
                    "optimizer_state": agent.optimizer.state_dict(), "torch_rng_state": torch.get_rng_state()})
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    """Load weights and optimizer; the caller decides whether to restore RNG."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("source_sha256") != source_hash():
        raise ValueError("The teaching source changed since this checkpoint")
    agent = make_agent(payload["config"], payload["seed"])
    agent.policy.load_state_dict(payload["policy_state"])
    with torch.no_grad():
        agent.log_std.copy_(payload["log_std"])
    agent.optimizer.load_state_dict(payload["optimizer_state"])
    state = {key: value for key, value in payload.items()
             if key not in ("policy_state", "log_std", "optimizer_state")}
    return agent, state


def evaluate_agent(agent, seeds, deterministic=True, deadline=None, stop_file=None):
    seeds = [int(seed) for seed in seeds]
    if not seeds:
        raise ValueError("Evaluation requires at least one seed")
    env = gym.make(ENV_NAME)
    was_training = agent.policy.training
    agent.policy.eval()
    returns, lengths = [], []
    try:
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                torch.manual_seed(action_seed(seed))
                try:
                    row = collect_episode(agent, env, seed, deterministic, deadline, stop_file)
                except DeadlineReached as error:
                    error.steps += sum(lengths)
                    raise
                returns.append(row["return"])
                lengths.append(row["length"])
    finally:
        env.close()
        agent.policy.train(was_training)
    values = np.asarray(returns, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "max": float(values.max()), "n": len(values),
            "returns": returns, "lengths": lengths, "seeds": seeds,
            "deterministic": bool(deterministic)}


def evaluate_checkpoint(checkpoint, seeds, deterministic=True, deadline=None):
    torch.set_num_threads(1)
    agent, _ = load_checkpoint(checkpoint)
    return evaluate_agent(agent, seeds, deterministic, deadline=deadline)


def _initial_state(seed, config):
    return {"status": "running", "seed": int(seed), "config": config,
            "steps": 0, "epoch": 0, "episodes": 0,
            "last_validation_mean": None, "best_validation_mean": None, "best_steps": None,
            "last_validation_steps": -1, "validation_streak": 0,
            "train_seconds": 0., "validation_seconds": 0., "wall_seconds": 0.,
            "wasted_steps": 0, "wasted_episodes": 0, "interrupted_validation_steps": 0}


def _summary(state):
    return {key: value for key, value in state.items() if key != "torch_rng_state"}


def _trim_uncommitted_logs(folder, state):
    """A crash between a log write and checkpoint replacement must not duplicate it."""
    training = folder / "training.csv"
    if training.exists():
        with training.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or TRAIN_FIELDS
            rows = [row for row in reader if int(row["steps"]) <= state["steps"]]
        temporary = training.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(training)
    validation = folder / "validation.jsonl"
    if validation.exists():
        rows = []
        for line in validation.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["steps"] <= state["last_validation_steps"]:
                rows.append(row)
        temporary = validation.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        temporary.replace(validation)


def train_trial(task):
    """Train/resume one trial; no partial batch is ever used for optimization."""
    folder = Path(task["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = _initial_state(task["seed"], dict(task.get("config", DEFAULT_CONFIG)))
    previous_wall = 0.
    agent = env = None
    batch_started = None
    trajectories = []

    def refresh_wall():
        state["wall_seconds"] = previous_wall + time.perf_counter() - started

    def publish(checkpoint=True):
        refresh_wall()
        if checkpoint:
            save_checkpoint(folder / "last.pt", agent, state)
        write_json(folder / "trial.json", _summary(state))

    try:
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass  # PyTorch allows configuring its interop pool only once.
        config = normalize_config(task.get("config"))
        target = int(task["target_steps"])
        interval = int(task.get("validation_interval", 100_000))
        seeds = list(task["validation_seeds"])
        if target <= 0 or interval <= 0 or not seeds:
            raise ValueError("target_steps, validation_interval and validation seeds must be nonempty/positive")
        deadline = task.get("deadline")
        stop_file = task.get("stop_file")
        early_stop = bool(task.get("early_stop", True))
        deterministic = bool(task.get("deterministic", True))
        config_file = folder / "config.json"
        metadata = {"config": config, "seed": int(task["seed"]), "env_name": ENV_NAME,
                    "source_sha256": source_hash(), "validation_seeds": seeds,
                    "validation_deterministic": deterministic,
                    "action_oob_fraction_definition": "fraction of action vectors with at least one component outside [-1,1]"}
        if config_file.exists():
            old = json.loads(config_file.read_text())
            for key in ("config", "seed", "source_sha256", "validation_seeds", "validation_deterministic"):
                if old[key] != metadata[key]:
                    raise ValueError(f"Cannot resume with changed {key}")
        else:
            write_json(config_file, metadata)
        if (folder / "last.pt").exists():
            agent, loaded = load_checkpoint(folder / "last.pt")
            if agent.config != config or agent.seed != int(task["seed"]):
                raise ValueError("Checkpoint configuration/seed does not match this trial")
            state = {**_initial_state(agent.seed, config), **loaded}
            torch.set_rng_state(state["torch_rng_state"])
            previous_wall = float(state["wall_seconds"])
            _trim_uncommitted_logs(folder, state)
        else:
            agent = make_agent(config, task["seed"])
            state = _initial_state(agent.seed, config)
            torch.manual_seed(action_seed(agent.seed))
        state.update({"status": "running", "target_steps": target, "validation_interval": interval})
        state.pop("stop_reason", None)
        publish()
        next_validation = (max(0, state["last_validation_steps"]) // interval + 1) * interval
        env = gym.make(ENV_NAME)

        def validate():
            nonlocal next_validation
            if state["last_validation_steps"] == state["steps"]:
                return
            validation_started = time.perf_counter()
            try:
                result = evaluate_agent(agent, seeds, deterministic, deadline, stop_file)
            except DeadlineReached as error:
                state["interrupted_validation_steps"] += error.steps
                raise
            finally:
                state["validation_seconds"] += time.perf_counter() - validation_started
            state["last_validation_steps"] = state["steps"]
            state["last_validation_mean"] = result["mean"]
            state["validation_streak"] = state["validation_streak"] + 1 if result["mean"] >= 300 else 0
            improved = state["best_validation_mean"] is None or result["mean"] > state["best_validation_mean"]
            if improved:
                state["best_validation_mean"] = result["mean"]
                state["best_steps"] = state["steps"]
            refresh_wall()
            result.update({"steps": state["steps"], "epoch": state["epoch"],
                           "train_seconds": state["train_seconds"],
                           "validation_seconds": state["validation_seconds"], "wall_seconds": state["wall_seconds"]})
            with (folder / "validation.jsonl").open("a") as handle:
                handle.write(json.dumps(result, allow_nan=False) + "\n")
            if improved:
                save_checkpoint(folder / "best.pt", agent, state)
            while next_validation <= state["steps"]:
                next_validation += interval
            publish()

        training_path = folder / "training.csv"
        needs_header = not training_path.exists() or training_path.stat().st_size == 0
        with training_path.open("a", newline="") as training_handle:
            writer = csv.DictWriter(training_handle, fieldnames=TRAIN_FIELDS)
            if needs_header:
                writer.writeheader()
                training_handle.flush()
            while state["steps"] < target:
                if early_stop and state["validation_streak"] >= 2:
                    state.update(status="solved_validation", stop_reason="two_consecutive_validation_means_at_least_300")
                    break
                check_stop(deadline, stop_file)
                before_batch_rng = torch.get_rng_state().clone()
                batch_started = time.perf_counter()
                trajectories = []
                try:
                    for index in range(config["batch_num"]):
                        seed = episode_seed(agent.seed, state["episodes"] + index)
                        trajectories.append(collect_episode(agent, env, seed, False, deadline, stop_file))
                except DeadlineReached as error:
                    state["wasted_steps"] += sum(row["length"] for row in trajectories) + error.steps
                    state["wasted_episodes"] += len(trajectories)
                    state["train_seconds"] += time.perf_counter() - batch_started
                    batch_started = None
                    torch.set_rng_state(before_batch_rng)
                    raise
                metrics = update(agent, trajectories)
                state["train_seconds"] += time.perf_counter() - batch_started
                batch_started = None
                state["steps"] += metrics.pop("steps")
                state["episodes"] += metrics.pop("episodes")
                state["epoch"] += 1
                refresh_wall()
                writer.writerow({**metrics, **{key: state[key] for key in
                    ("steps", "epoch", "episodes", "train_seconds", "wall_seconds")}})
                training_handle.flush()
                publish()
                check_stop(deadline, stop_file)
                if state["steps"] >= next_validation or state["steps"] >= target:
                    validate()
                    if early_stop and state["validation_streak"] >= 2:
                        state.update(status="solved_validation", stop_reason="two_consecutive_validation_means_at_least_300")
                        break
            if state["status"] == "running":
                if early_stop and state["validation_streak"] >= 2:
                    state.update(status="solved_validation", stop_reason="two_consecutive_validation_means_at_least_300")
                else:
                    validate()  # Also handles a resumed checkpoint already at its target.
                    if early_stop and state["validation_streak"] >= 2:
                        state.update(status="solved_validation", stop_reason="two_consecutive_validation_means_at_least_300")
                    else:
                        state.update(status="complete", stop_reason="target_steps")
        publish()
    except DeadlineReached as error:
        state.update(status="deadline", stop_reason=error.reason)
        publish(checkpoint=agent is not None)
    except Exception as error:
        if batch_started is not None:
            state["train_seconds"] += time.perf_counter() - batch_started
            state["wasted_steps"] += sum(row["length"] for row in trajectories) + int(getattr(error, "steps", 0))
            state["wasted_episodes"] += len(trajectories)
        state.update(status="failed", stop_reason="exception", error=f"{type(error).__name__}: {error}")
        with (folder / "error.txt").open("a") as handle:
            handle.write(traceback.format_exc() + "\n")
        publish(checkpoint=False)  # Keep the last verified policy, never overwrite it with NaNs.
    finally:
        if env is not None:
            env.close()
    return _summary(state)
