"""固定 Batch 10，把整局回报换成 reward-to-go。"""
import argparse
import sys
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '01_batch_size'))

from batch_size_experiment import EPISODE_STEPS, EVAL_EVERY, SEEDS
from vanilla_reinforce import (
    ACTION_METRIC_TITLES, compute_action_metrics, evaluate,
    get_action, get_distribution, network,
)

BATCH_SIZE = 10


def reward_to_go(rewards):
    # [轨迹数, 步数]：每条轨迹沿时间轴倒着累加，不跨轨迹，不打折。
    return rewards.flip(-1).cumsum(-1).flip(-1)


def rollout(env, policy, log_std, reset_seed):
    obs, _ = env.reset(seed=reset_seed)
    observations, actions, rewards = [], [], []
    while True:
        action = get_action(policy, torch.as_tensor(obs), log_std.exp()).numpy()
        observations.append(obs)
        actions.append(action)  # 保存环境裁剪前的动作，用于计算 log probability。
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            assert len(rewards) == EPISODE_STEPS
            return np.asarray(observations), np.asarray(actions), rewards


def train(seed, total_steps, csv_path):
    env = gym.make("Pendulum-v1")
    eval_env = gym.make("Pendulum-v1")
    torch.manual_seed(seed)
    policy = network([3, 32, 32, 1])
    log_std = nn.Parameter(torch.zeros(1))
    parameters = list(policy.parameters()) + [log_std]
    optimizer = torch.optim.Adam(parameters, lr=0.001)
    action_low = torch.as_tensor(env.action_space.low)
    action_high = torch.as_tensor(env.action_space.high)
    steps_per_update = BATCH_SIZE * EPISODE_STEPS

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["update", "env_steps", "train_return_mean",
                         "eval_return_mean", "grad_norm", "approx_kl", *ACTION_METRIC_TITLES])
        for steps in range(steps_per_update, total_steps + 1, steps_per_update):
            batch = [
                rollout(env, policy, log_std, seed if steps == steps_per_update and i == 0 else None)
                for i in range(BATCH_SIZE)
            ]
            obs, actions, rewards = (torch.tensor(np.asarray(x), dtype=torch.float32)
                                     for x in zip(*batch))

            dist = get_distribution(policy, obs, log_std.exp())
            metrics = compute_action_metrics(dist, actions, action_low, action_high)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            # 与上轮同样沿时间求和、沿轨迹取平均。唯一改动是每步的回报权重。
            loss = -(log_probs * reward_to_go(rewards)).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.cat([p.grad.flatten() for p in parameters]).norm().item()
            optimizer.step()

            with torch.no_grad():
                new_log_probs = get_distribution(policy, obs, log_std.exp()).log_prob(actions).sum(dim=-1)
                kl = (log_probs - new_log_probs).mean().item()

            score = evaluate(policy, eval_env) if steps % EVAL_EVERY == 0 else float("nan")
            writer.writerow([steps // steps_per_update, steps, rewards.sum(dim=1).mean().item(),
                             score, grad_norm, kl, *metrics.values()])
            file.flush()
    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("reward_to_go_results"))
    args = parser.parse_args()
    if args.steps < EVAL_EVERY or args.steps % EVAL_EVERY:
        parser.error("--steps must be a positive multiple of 2000")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for seed in SEEDS:
        train(seed, args.steps, args.output / f"rtg_seed{seed}.csv")
        print(f"Finished seed={seed}, steps={args.steps}", flush=True)
