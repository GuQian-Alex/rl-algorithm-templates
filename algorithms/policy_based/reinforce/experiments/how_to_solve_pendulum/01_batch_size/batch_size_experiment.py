"""Pendulum REINFORCE: 每次用 1 条还是 10 条完整轨迹更新？"""
import argparse
import sys
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vanilla_reinforce import (
    ACTION_METRIC_TITLES, compute_action_metrics, evaluate,
    get_action, get_distribution, network, plt,
)

EPISODE_STEPS = 200
EVAL_EVERY = 2_000
SEEDS = (0, 1, 2)
BATCH_SIZES = (1, 10)


def batch_loss(log_probs, returns):
    # log_probs: [轨迹数, 每条轨迹的步数]；returns: [轨迹数]
    # 轨迹内沿用原版求和；仅在轨迹之间取平均。
    return -(log_probs * returns[:, None]).sum(dim=1).mean()


def rollout(env, policy, log_std, reset_seed):
    obs, _ = env.reset(seed=reset_seed)
    observations, actions, rewards = [], [], []
    while True:
        action = get_action(policy, torch.as_tensor(obs), log_std.exp()).numpy()
        observations.append(obs)
        actions.append(action)  # 保存裁剪前的动作，与原版一致。
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            assert len(rewards) == EPISODE_STEPS
            return np.asarray(observations), np.asarray(actions), sum(rewards)


def train(batch_size, seed, total_steps, csv_path):
    env = gym.make("Pendulum-v1")
    eval_env = gym.make("Pendulum-v1")
    torch.manual_seed(seed)
    policy = network([3, 32, 32, 1])
    log_std = nn.Parameter(torch.zeros(1))
    parameters = list(policy.parameters()) + [log_std]
    optimizer = torch.optim.Adam(parameters, lr=0.001)
    action_low = torch.as_tensor(env.action_space.low)
    action_high = torch.as_tensor(env.action_space.high)
    steps_per_update = batch_size * EPISODE_STEPS

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["update", "env_steps", "train_return_mean",
                         "eval_return_mean", "grad_norm", "approx_kl",
                         *ACTION_METRIC_TITLES])
        for steps in range(steps_per_update, total_steps + 1, steps_per_update):
            batch = [
                rollout(env, policy, log_std, seed if steps == steps_per_update and i == 0 else None)
                for i in range(batch_size)
            ]
            obs, actions, returns = (torch.tensor(np.asarray(x), dtype=torch.float32)
                                     for x in zip(*batch))

            dist = get_distribution(policy, obs, log_std.exp())
            metrics = compute_action_metrics(dist, actions, action_low, action_high)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            loss = batch_loss(log_probs, returns)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.cat([p.grad.flatten() for p in parameters]).norm().item()
            optimizer.step()

            with torch.no_grad():
                new_log_probs = get_distribution(policy, obs, log_std.exp()).log_prob(actions).sum(dim=-1)
                kl = (log_probs - new_log_probs).mean().item()

            score = evaluate(policy, eval_env) if steps % EVAL_EVERY == 0 else float("nan")
            writer.writerow([steps // steps_per_update, steps,
                             returns.mean().item(), score, grad_norm, kl, *metrics.values()])
            file.flush()

    env.close()
    eval_env.close()


def plot_results(output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    axes = axes.ravel()
    for batch_size, color in zip(BATCH_SIZES, ("#2563eb", "#db6517")):
        scores = []
        for ax, seed in zip(axes, SEEDS):
            rows = np.genfromtxt(output / f"batch{batch_size}_seed{seed}.csv",
                                 delimiter=",", names=True)
            valid = np.isfinite(rows["eval_return_mean"])
            steps = rows["env_steps"][valid] / 1000
            score = rows["eval_return_mean"][valid]
            scores.append(score)
            ax.plot(steps, score, color=color, alpha=.85)
            ax.set_title(f"Seed {seed}")
        scores = np.array(scores)
        mean, std = scores.mean(axis=0), scores.std(axis=0, ddof=1)
        axes[3].plot(steps, mean, color=color, label=f"Batch {batch_size}")
        axes[3].fill_between(steps, mean - std, mean + std, color=color, alpha=.12)
    for ax in axes:
        ax.axhline(-1071.73, color="#64748b", linestyle="--", linewidth=1)
        ax.grid(alpha=.18)
    axes[3].set_title("3-seed mean ± 1 SD")
    axes[3].legend(loc="lower right", frameon=False)
    fig.suptitle("Pendulum | REINFORCE, same interaction budget\nDashed line: zero torque on the same evaluation states")
    fig.supxlabel("Training environment steps (thousands)")
    fig.supylabel("Evaluation return (higher is better)")
    fig.tight_layout()
    fig.savefig(output / "pendulum_batch_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("batch_size_results"))
    args = parser.parse_args()
    if args.steps < EVAL_EVERY or args.steps % EVAL_EVERY:
        parser.error("--steps must be a positive multiple of 2000")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    for batch in BATCH_SIZES:
        for seed in SEEDS:
            train(batch, seed, args.steps, args.output / f"batch{batch}_seed{seed}.csv")
            print(f"Finished batch={batch}, seed={seed}, steps={args.steps}", flush=True)
    plot_results(args.output)
