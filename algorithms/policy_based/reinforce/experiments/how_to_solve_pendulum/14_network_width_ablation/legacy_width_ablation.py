"""Pendulum ablation: compare policy widths 64 and 32 in the historical recipe."""
import argparse
import csv
import msvcrt
from pathlib import Path
from types import SimpleNamespace
import sys

import gymnasium as gym
import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vanilla_reinforce import evaluate


def train(seed, target, output, width):
    # Reuse the two original training kernels rather than reimplementing them.
    archive = Path(__file__).resolve().parents[1] / "11_no_value_recipes" / "legacy"
    sys.path[:0] = [str(archive), str(archive / "vendor")]
    from scalable_env import ArrayCollector
    from scalable_update import update_arrays
    from minimal_study.models import GaussianPolicy

    def rng(role):
        state = np.random.SeedSequence([2026111001, seed, role]).generate_state(1)
        return int(state[0])

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(rng(1))
    actor = GaussianPolicy(initial_log_std=0.)
    if width != 64:
        # Same Linear/Tanh layout and initializer; only the two hidden widths change.
        torch.manual_seed(rng(1))
        nn = torch.nn
        actor.mean = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width),
                                   nn.Tanh(), nn.Linear(width, 1))
    optimizer = torch.optim.Adam(actor.parameters(), lr=.001, eps=1e-8)
    reset_rng, noise_rng = np.random.default_rng(rng(3)), np.random.default_rng(rng(4))
    config = SimpleNamespace(episodes_per_actor_update=50, C=False, S=False, T=False,
                             G=False, centering="update", scaling="update",
                             actor_loss_reduction="sum", gamma=.97,
                             weight_sd_correction=1, weight_sd_epsilon=np.finfo(np.float32).eps)
    collector = ArrayCollector(50)
    eval_env = gym.make("Pendulum-v1")
    path = output / f"width{width}_seed{seed}.csv"
    checkpoint = path.with_suffix(".pt")
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert saved["seed"] == seed and saved["target"] == target and saved["width"] == width
        actor.load_state_dict(saved["actor"])
        optimizer.load_state_dict(saved["optimizer"])
        reset_rng.bit_generator.state = saved["reset"]
        noise_rng.bit_generator.state = saved["noise"]
        path.write_bytes(saved["csv"])
        start = saved["steps"]
    elif path.exists():
        raise FileExistsError(path)

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if start == 0:
            writer.writerow(["update", "env_steps", "train_return_mean", "eval_return_mean", "grad_norm"])
        for steps in range(start + 10_000, target + 1, 10_000):
            resets = reset_rng.integers(0, 2**32, size=50, dtype=np.uint32)
            noise = noise_rng.standard_normal((50, 200, 1)).astype(np.float32)
            data = collector.collect(actor, resets, noise, actor_version=steps // 10_000 - 1)
            m = update_arrays(actor, optimizer, data["observations"], data["actions"], data["rewards"], config)
            score = evaluate(actor.mean, eval_env) if steps % 200_000 == 0 else float("nan")
            writer.writerow([steps // 10_000, steps, m["training_return"], score, m["actor_gradient_norm"]])
            file.flush()
            if steps % 200_000 == 0 or steps == target:
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(dict(seed=seed, width=width, target=target, steps=steps, actor=actor.state_dict(),
                                optimizer=optimizer.state_dict(), reset=reset_rng.bit_generator.state,
                                noise=noise_rng.bit_generator.state, csv=path.read_bytes()), tmp)
                tmp.replace(checkpoint)
                print(f"width={width} seed={seed}, steps={steps}, mean-action return={score:.2f}", flush=True)
    collector.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--width", type=int, choices=(32, 64), default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10_000_000)
    args = parser.parse_args()
    if args.steps < 10_000 or args.steps % 10_000:
        parser.error("--steps must be a positive multiple of 10000")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"width{args.width}_seed{args.seed}.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        train(args.seed, args.steps, args.output, args.width)
    print(f"completed width={args.width} seed={args.seed}, steps={args.steps}", flush=True)
