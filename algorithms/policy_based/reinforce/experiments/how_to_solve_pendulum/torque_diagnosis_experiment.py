"""用上一轮轨迹判断力矩是在推还是在刹，不重新训练。"""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np


def inspect(directory, seed, dt):
    data = np.genfromtxt(directory / f"trajectory_seed{seed}.csv", delimiter=",", names=True)
    for k in range(10000, 10010):
        run = data[data["eval_seed"] == k][:-1]  # 末状态没有动作
        if abs(run[0]["angle_deg"]) <= 15:
            continue
        power = run["torque_nm"] * run["angular_speed_rad_s"]
        top_fast = (abs(run["angle_deg"]) <= 15) & (abs(run["angular_speed_rad_s"]) > 1)
        print(f"seed {seed}, 起点 {k}: 总做功 {dt * power.sum():+.3f} J；"
              f"顶部快转时，推 {(power[top_fast] > 0).sum()} 步，刹 {(power[top_fast] < 0).sum()} 步")
    return data[data["eval_seed"] == 10001]


def brake_from(env, run, time):
    dt = env.unwrapped.dt
    step = round(time / dt)
    row = run[step]
    angle, omega, torque = row["angle_deg"], row["angular_speed_rad_s"], row["torque_nm"]

    def reset():
        env.reset(seed=10001)
        env.unwrapped.state = np.array([np.deg2rad(angle), omega])

    brake = -np.sign(omega) * env.unwrapped.max_torque
    for label, action in [("原动作", torque), ("零力矩", 0), ("反向满力矩", brake)]:
        reset()
        obs, *_ = env.step([action])
        if label == "原动作":
            assert np.isclose(obs[2], run[step + 1]["angular_speed_rad_s"], atol=3e-6)
        print(f"{time:.2f}s {label}：下一步角速度 {obs[2]:+.3f} rad/s")

    # 从同一个状态开始，最多观察 1 秒；不重新训练，也不把这当完整平衡控制。
    reset()
    for n in range(1, 21):
        obs, *_ = env.step([brake])
        deg = np.degrees(np.arctan2(obs[1], obs[0]))
        if abs(deg) <= 15 and abs(obs[2]) <= 1:
            print(f"{n * dt:.2f}s 后在顶部减到 1 rad/s 以内（角度 {deg:+.2f}°）")
            return
        if deg * np.sign(omega) > 15 or obs[2] * omega <= 0:
            break
    print("未在顶部降到 1 rad/s 以内")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="上一轮轨迹 CSV 所在目录")
    args = parser.parse_args()
    env = gym.make("Pendulum-v1")
    inspect(args.directory, 0, env.unwrapped.dt)
    orange = inspect(args.directory, 1, env.unwrapped.dt)
    for time in (4.70, 7.45, 7.60):
        brake_from(env, orange, time)
    env.close()
