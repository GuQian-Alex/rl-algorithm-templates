"""复现价值基线训练，记录最终策略在相同起点的实际摆动轨迹。"""
import argparse
import sys
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '05_value_baseline'))

import value_baseline_experiment as baseline

EVAL_SEEDS = range(10000, 10010)
TOTAL_STEPS = 200_000


@torch.no_grad()
def replay(policy):
    env = gym.make("Pendulum-v1")
    rows = []
    for seed in EVAL_SEEDS:
        obs, _ = env.reset(seed=seed)
        step = 0
        while True:
            angle = np.degrees(np.arctan2(obs[1], obs[0]))
            speed = obs[2]
            time = step * env.unwrapped.dt
            if step == env.spec.max_episode_steps:
                rows.append((seed, step, time, angle, speed, None, None))
                break
            action = policy(torch.as_tensor(obs, dtype=torch.float32)).cpu().numpy()
            obs, reward, _, _, _ = env.step(action)
            torque = np.clip(action, env.action_space.low, env.action_space.high).item()
            rows.append((seed, step, time, angle, speed, torque, reward))
            step += 1
    env.close()
    return rows


def run(seed, output):
    original_evaluate = baseline.evaluate
    evaluations = 0

    def record_final_policy(policy, env):
        nonlocal evaluations
        score = original_evaluate(policy, env)
        evaluations += 1
        if evaluations * baseline.EVAL_EVERY == TOTAL_STEPS:
            torch.save(policy.state_dict(), output / f"policy_seed{seed}.pt")
        return score

    # 只旁路保存最后一次评估的策略，不改训练或原有评估。
    baseline.evaluate = record_final_policy
    try:
        baseline.train(seed, TOTAL_STEPS, output / f"value_seed{seed}.csv")
    finally:
        baseline.evaluate = original_evaluate

    policy = baseline.network([3, 32, 32, 1])
    policy.load_state_dict(torch.load(output / f"policy_seed{seed}.pt", weights_only=True))
    with (output / f"trajectory_seed{seed}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["eval_seed", "step", "time_s", "angle_deg",
                         "angular_speed_rad_s", "torque_nm", "reward"])
        writer.writerows(replay(policy))


def plot(output, eval_seed=10001):
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    chinese = font_path.is_file()
    font = FontProperties(fname=font_path if chinese else None)
    fig, (angle_ax, speed_ax) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    for seed, color in [(0, "#2670bd"), (1, "#c35b12")]:
        data = np.genfromtxt(output / f"trajectory_seed{seed}.csv", delimiter=",", names=True)
        data = data[data["eval_seed"] == eval_seed]
        for ax, column in [(angle_ax, "angle_deg"), (speed_ax, "angular_speed_rad_s")]:
            ax.plot(data["time_s"], np.abs(data[column]), color=color, lw=2, label=f"seed {seed}")

    title = "Pendulum：同一起点的两条轨迹" if chinese else "Pendulum: same starting state"
    fig.suptitle(title, fontproperties=font, fontsize=19, y=0.98)
    angle_ax.set_title("离竖直向上有多远（度）" if chinese else "Angle from upright (degrees)",
                       loc="left", fontproperties=font, fontsize=14)
    speed_ax.set_title("摆动有多快（弧度/秒）" if chinese else "Angular speed (rad/s)",
                       loc="left", fontproperties=font, fontsize=14)
    speed_ax.set_xlabel("时间（秒）" if chinese else "Time (s)", fontproperties=font, fontsize=13)
    angle_ax.set(ylim=(-4, 184), yticks=[0, 45, 90, 135, 180])
    speed_ax.set(xlim=(0, 10), ylim=(-0.2, 8.3), xticks=range(0, 11, 2), yticks=range(0, 9, 2))
    angle_ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.36))
    for ax in (angle_ax, speed_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    fig.subplots_adjust(left=0.115, right=0.965, bottom=0.10, top=0.80, hspace=0.31)
    fig.savefig(output / "Pendulum实际轨迹.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[0, 1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.plot:
        plot(args.output)
    elif args.seed is not None:
        run(args.seed, args.output)
    else:
        parser.error("choose --seed or --plot")
