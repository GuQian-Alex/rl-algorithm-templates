"""固定 Pendulum 策略，比较 1 局与 10 局的 REINFORCE 梯度噪声。"""
import argparse
import sys
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '01_batch_size'))

from batch_size_experiment import rollout
from vanilla_reinforce import get_distribution, network, plt

SEEDS = (0, 1, 2)
BATCH_SIZE = 10


def trajectory_gradients(seed, groups):
    torch.manual_seed(seed)
    policy = network([3, 32, 32, 1])
    log_std = nn.Parameter(torch.zeros(1))
    parameters = tuple(policy.parameters()) + (log_std,)
    snapshots = [p.detach().clone() for p in parameters]

    env = gym.make("Pendulum-v1")
    gradients = []
    for i in range(groups * BATCH_SIZE):
        obs, actions, total_return = rollout(env, policy, log_std, 100_000 + i)
        dist = get_distribution(policy, torch.as_tensor(obs), log_std.exp())
        loss = -dist.log_prob(torch.as_tensor(actions)).sum() * total_return
        parts = torch.autograd.grad(loss, parameters)
        gradients.append(torch.cat([part.flatten() for part in parts]).numpy())
    env.close()

    # autograd.grad 只计算梯度；整轮既没有 optimizer，也没有参数更新。
    assert all(torch.equal(p, before) for p, before in zip(parameters, snapshots))
    return np.asarray(gradients)


def noise_variance(gradients):
    # 每个参数梯度的样本方差求和，即协方差矩阵的迹。
    return gradients.var(axis=0, ddof=1, dtype=np.float64).sum()


def compare(gradients):
    groups = gradients.reshape(-1, BATCH_SIZE, gradients.shape[-1])
    means = groups.mean(axis=1, dtype=np.float64)
    np.testing.assert_allclose(means.mean(axis=0),
                               gradients.mean(axis=0, dtype=np.float64))
    single = noise_variance(gradients)
    ten = noise_variance(means)
    return single, ten, ten / single


def plot(results, output):
    ratios = [row["variance_ratio"] for row in results]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(range(len(ratios)), ratios, color="#2563eb", width=.54)
    ax.axhline(.1, color="#e57923", linestyle="--", label="Independent-draw expectation: 10%")
    for index, ratio in enumerate(ratios):
        ax.text(index, ratio + .004, f"{ratio:.1%}", ha="center", fontsize=12)
    ax.set_xticks(range(len(ratios)), [f"Frozen policy {seed}" for seed in SEEDS])
    ax.set_ylim(0, max(.15, max(ratios) + .025))
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_ylabel("Batch 10 noise variance / Batch 1 variance")
    ax.set_title("Pendulum REINFORCE: averaging 10 rollouts")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "pendulum_gradient_noise.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=100)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("gradient_noise_results"))
    args = parser.parse_args()
    if args.groups < 2:
        parser.error("--groups must be at least 2")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    results = []
    for seed in SEEDS:
        gradients = trajectory_gradients(seed, args.groups)
        single, ten, ratio = compare(gradients)
        np.save(args.output / f"gradients_seed{seed}.npy", gradients)
        row = {"policy_seed": seed, "trajectories": len(gradients),
               "groups_of_ten": args.groups, "variance_batch1": single,
               "variance_batch10": ten, "variance_ratio": ratio,
               "rms_ratio": np.sqrt(ratio)}
        results.append(row)
        print(row, flush=True)

    with (args.output / "noise_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    plot(results, args.output)
