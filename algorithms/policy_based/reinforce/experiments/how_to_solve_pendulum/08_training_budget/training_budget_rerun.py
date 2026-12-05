"""Batch 10 + reward-to-go，增加一个独立的状态价值基线。"""
import argparse
import sys
import csv
import os
import msvcrt
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '04_reward_to_go'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '05_value_baseline'))

from reward_to_go_experiment import BATCH_SIZE, EPISODE_STEPS, EVAL_EVERY, SEEDS, reward_to_go, rollout
from vanilla_reinforce import ACTION_METRIC_TITLES, compute_action_metrics, evaluate, get_distribution, network

VALUE_SCALE = 1_000.0
VALUE_UPDATES = 5


def value_inputs(obs):
    # obs 是 [轨迹数, 步数, 3]。剩余步数只给价值网络，不给策略。
    steps = obs.shape[1]
    remaining = torch.arange(steps, 0, -1, dtype=obs.dtype) / EPISODE_STEPS
    remaining = remaining[None, :, None].expand(obs.shape[0], -1, -1)
    return torch.cat((obs, remaining), dim=-1)


def make_value_network(seed):
    # 保留策略的随机采样序列；价值头从 V=0 开始。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 10_000)
        value = network([4, 32, 1])
    nn.init.zeros_(value[-2].weight)
    nn.init.zeros_(value[-2].bias)
    return value


def train(seed, total_steps, csv_path, eval_every=200_000, save_every=20_000):
    checkpoint = csv_path.with_suffix(".pt")
    state = torch.load(checkpoint, weights_only=False) if checkpoint.exists() else None
    start = state["steps"] if state else 0
    env = gym.make("Pendulum-v1")
    eval_env = gym.make("Pendulum-v1")
    torch.manual_seed(seed)
    policy = network([3, 32, 32, 1])
    log_std = nn.Parameter(torch.zeros(1))
    parameters = list(policy.parameters()) + [log_std]
    optimizer = torch.optim.Adam(parameters, lr=0.001)
    value = make_value_network(seed)
    value_optimizer = torch.optim.Adam(value.parameters(), lr=0.001)
    action_low = torch.as_tensor(env.action_space.low)
    action_high = torch.as_tensor(env.action_space.high)
    steps_per_update = BATCH_SIZE * EPISODE_STEPS

    if state:
        policy.load_state_dict(state["policy"])
        value.load_state_dict(state["value"])
        with torch.no_grad():
            log_std.copy_(state["log_std"])
        optimizer.load_state_dict(state["optimizer"])
        value_optimizer.load_state_dict(state["value_optimizer"])
        env.unwrapped.np_random.bit_generator.state = state["env_rng"]
        torch.set_rng_state(state["torch_rng"])
        # Each rollout starts with reset(); the preceding episode has ended.
        csv_path.write_bytes(state["csv"])
    elif csv_path.exists():
        raise FileExistsError(f"CSV without a checkpoint: {csv_path}")

    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not state:
            writer.writerow(["update", "env_steps", "train_return_mean", "eval_return_mean",
                             "grad_norm", "approx_kl", *ACTION_METRIC_TITLES,
                             "value_rmse", "zero_value_rmse"])
        for steps in range(start + steps_per_update, total_steps + 1, steps_per_update):
            batch = [
                rollout(env, policy, log_std, seed if steps == steps_per_update and i == 0 else None)
                for i in range(BATCH_SIZE)
            ]
            obs, actions, rewards = (torch.tensor(np.asarray(x), dtype=torch.float32)
                                     for x in zip(*batch))
            returns = reward_to_go(rewards)
            inputs = value_inputs(obs)

            # 在价值网络看过这批 G 之前预测；策略 loss 不反传进价值网络。
            with torch.no_grad():
                prediction = value(inputs).squeeze(-1) * VALUE_SCALE
                advantage = returns - prediction

            dist = get_distribution(policy, obs, log_std.exp())
            metrics = compute_action_metrics(dist, actions, action_low, action_high)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            loss = -(log_probs * advantage).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.cat([p.grad.flatten() for p in parameters]).norm().item()
            optimizer.step()

            # 缩放只用于价值网络拟合；策略用的是原始分数单位。
            for _ in range(VALUE_UPDATES):
                value_loss = (value(inputs).squeeze(-1) - returns / VALUE_SCALE).square().mean()
                value_optimizer.zero_grad()
                value_loss.backward()
                value_optimizer.step()

            with torch.no_grad():
                new_log_probs = get_distribution(policy, obs, log_std.exp()).log_prob(actions).sum(dim=-1)
                kl = (log_probs - new_log_probs).mean().item()

            score = evaluate(policy, eval_env) if steps % eval_every == 0 else float("nan")
            writer.writerow([steps // steps_per_update, steps, rewards.sum(dim=1).mean().item(),
                             score, grad_norm, kl, *metrics.values(),
                             advantage.square().mean().sqrt().item(),
                             returns.square().mean().sqrt().item()])
            file.flush()
            if steps % save_every == 0 or steps == total_steps:
                state = dict(steps=steps, policy=policy.state_dict(), value=value.state_dict(),
                             log_std=log_std.detach(), optimizer=optimizer.state_dict(),
                             value_optimizer=value_optimizer.state_dict(),
                             torch_rng=torch.get_rng_state(),
                             env_rng=env.unwrapped.np_random.bit_generator.state,
                             csv=csv_path.read_bytes())
                tmp = checkpoint.with_suffix(".tmp")
                with tmp.open("wb") as saved:
                    torch.save(state, saved)
                    saved.flush()
                    os.fsync(saved.fileno())
                tmp.replace(checkpoint)
            if steps % eval_every == 0:
                print(f"seed={seed}, steps={steps}, mean-action return={score:.2f}", flush=True)
    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    lockfile = args.output / f"seed{args.seed}.lock"
    with lockfile.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        train(args.seed, 10_000_000, args.output / f"value_seed{args.seed}.csv")
        print(f"completed seed={args.seed}, steps=10000000", flush=True)
