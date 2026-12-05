"""Freeze the verified Pendulum teacher and record whole demonstration episodes."""
import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn


DEV_SEEDS = list(range(31000, 31030))
TRAIN_SEEDS = list(range(32000, 32096))
VALIDATION_SEEDS = list(range(32096, 32128))
FINAL_SEEDS = list(range(33000, 33050))  # Reserved; never rolled out here.


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_teacher(state):
    teacher = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64),
                            nn.Tanh(), nn.Linear(64, 1))
    teacher.load_state_dict(state, strict=True)
    return teacher.eval().requires_grad_(False)


@torch.inference_mode()
def rollout(env, teacher, seed):
    obs, _ = env.reset(seed=seed)
    rows = []
    for _ in range(200):
        # The historical teacher executes the clipped mean, not a sampled action.
        raw = teacher(torch.from_numpy(obs)).numpy()
        action = np.clip(raw, env.action_space.low, env.action_space.high)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        rows.append((obs, action, reward, next_obs, terminated, truncated,
                     bool(np.any(raw != action))))
        obs = next_obs
        if terminated or truncated:
            break
    return zip(*rows)


def collect(env, teacher, seeds):
    names = ("observations", "actions", "rewards", "next_observations",
             "terminated", "truncated", "action_clipped")
    episodes = [dict(zip(names, rollout(env, teacher, seed))) for seed in seeds]
    return {**{name: np.asarray([episode[name] for episode in episodes])
               for name in names}, "reset_seeds": np.asarray(seeds)}


def summary(data):
    returns = data["rewards"].sum(axis=1)
    return {"episodes": len(returns), "steps": data["rewards"].size,
            "mean_return": float(returns.mean()), "min_return": float(returns.min()),
            "max_return": float(returns.max()), "at_least_minus_200": int((returns >= -200).sum()),
            "clipped_action_fraction": float(data["action_clipped"].mean()),
            "returns": returns.tolist()}


def verify(data, seeds):
    n = len(seeds)
    assert data["observations"].shape == data["next_observations"].shape == (n, 200, 3)
    assert data["actions"].shape == (n, 200, 1)
    assert data["rewards"].shape == (n, 200)
    assert np.array_equal(data["reset_seeds"], seeds)
    for key in ("observations", "actions", "rewards", "next_observations"):
        assert np.isfinite(data[key]).all()
    assert np.max(np.abs(data["actions"])) <= 2
    assert np.array_equal(data["next_observations"][:, :-1], data["observations"][:, 1:])
    assert not data["terminated"].any()
    assert not data["truncated"][:, :-1].any() and data["truncated"][:, -1].all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    seed_groups = DEV_SEEDS + TRAIN_SEEDS + VALIDATION_SEEDS + FINAL_SEEDS
    assert len(set(seed_groups)) == len(seed_groups)
    source_hash = sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert checkpoint["steps"] == 10_000_000
    # Keep only the mean network. No optimizer state or learned exploration noise.
    state = {key.removeprefix("mean."): value for key, value in checkpoint["actor"].items()
             if key.startswith("mean.")}
    teacher = load_teacher(state)

    with gym.make("Pendulum-v1", g=10.0) as env:
        dev = collect(env, teacher, DEV_SEEDS)
        verify(dev, DEV_SEEDS)
        dev_score = summary(dev)
        print(f"Teacher: {dev_score['mean_return']:.2f} across {len(DEV_SEEDS)} dev starts")
        if dev_score["mean_return"] < -200:
            raise SystemExit("Teacher failed the development threshold; no dataset written.")

        args.output.mkdir(parents=True)
        frozen_path = args.output / "teacher_mean.pt"
        torch.save(teacher.state_dict(), frozen_path)
        frozen = load_teacher(torch.load(frozen_path, map_location="cpu", weights_only=True))
        assert all(torch.equal(a, b) for a, b in zip(teacher.parameters(), frozen.parameters()))
        for name, seeds in (("train", TRAIN_SEEDS), ("validation", VALIDATION_SEEDS)):
            data = collect(env, frozen, seeds)
            verify(data, seeds)
            np.savez_compressed(args.output / f"{name}.npz", **data)

    # Read both saved files back and replay their seeds with the reloaded teacher.
    scores = {}
    with gym.make("Pendulum-v1", g=10.0) as env:
        for name, seeds in (("train", TRAIN_SEEDS), ("validation", VALIDATION_SEEDS)):
            with np.load(args.output / f"{name}.npz", allow_pickle=False) as saved:
                verify(saved, seeds)
                replayed = collect(env, frozen, seeds)
                assert all(np.array_equal(saved[k], v) for k, v in replayed.items())
                scores[name] = summary(saved)

    assert sha256(args.checkpoint) == source_hash
    manifest = {
        "env": "Pendulum-v1", "gravity": 10, "episode_steps": 200,
        "teacher_action": "clip(mean(observation), -2, 2), deterministic",
        "source_checkpoint": args.checkpoint.as_posix(), "source_sha256": source_hash,
        "source_training_seed": checkpoint["seed"], "source_training_steps": checkpoint["steps"],
        "versions": {"gymnasium": gym.__version__, "numpy": np.__version__, "torch": torch.__version__},
        "dev_reset_seeds": DEV_SEEDS, "reserved_final_eval_seeds": FINAL_SEEDS,
        "teacher_dev": dev_score, **scores, "exact_data_replay_verified": True,
        "sha256": {name: sha256(args.output / name) for name in
                   ("teacher_mean.pt", "train.npz", "validation.npz")},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: {k: v for k, v in val.items() if k != "returns"}
                      for key, val in {"dev": dev_score, **scores}.items()}, indent=2))


if __name__ == "__main__":
    main()

