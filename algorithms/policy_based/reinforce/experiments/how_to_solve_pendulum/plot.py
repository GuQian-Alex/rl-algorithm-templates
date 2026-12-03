"""合并 runs 中最新 5 次运行，分别画均值 + min-max、均值 ± 标准差。

运行：python plot.py
输出：runs/combined_latest_5/ 下最多十六张 PNG 和所选运行目录列表。
原有四项指标为必需列，四项动作诊断指标为可选列。
可选指标仅在所有选中运行都包含该列时绘制，否则跳过并移除其旧图。
原文件名是 min-max 图，带 _std 后缀的是 ±1 个样本标准差（ddof=1）图。
所有统计都基于原始数据，不进行平滑或插值。
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS_DIR = Path(__file__).resolve().parent / "runs"
NUM_RUNS = 5
OUTPUT_DIR = RUNS_DIR / f"combined_latest_{NUM_RUNS}"
REQUIRED_METRICS = {
    "episode_return_mean": "Training return",
    "eval_return_mean": "Evaluation return",
    "grad_norm": "Gradient norm",
    "approx_kl": "Approximate KL",
}
OPTIONAL_METRICS = {
    "action_std": "Action standard deviation",
    "mu_abs_mean": "Mean absolute policy mean",
    "mu_clip_rate": "Policy mean clipping rate",
    "action_clip_rate": "Action clipping rate",
}
METRICS = {**REQUIRED_METRICS, **OPTIONAL_METRICS}


def load_log(csv_path):
    """读取一份训练日志，并检查时间轴。"""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        required = {"env_steps", *REQUIRED_METRICS}
        missing = required - columns
        if missing:
            raise ValueError(f"{csv_path} 缺少列：{sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{csv_path} 没有数据")

    steps = np.array([int(row["env_steps"]) for row in rows], dtype=np.int64)
    if np.any(np.diff(steps) <= 0):
        raise ValueError(f"{csv_path} 的 env_steps 必须严格递增且不能重复")

    values = {
        metric: np.array([float(row[metric]) for row in rows])
        for metric in METRICS
        if metric in columns
    }
    return steps, values


def aggregate_logs(logs):
    """按共同 env_steps 对齐，跨运行计算 mean/min/max 和样本标准差。"""
    if len(logs) < 2:
        raise ValueError("计算样本标准差至少需要 2 次运行")
    common_steps = logs[0][0]
    for steps, _ in logs[1:]:
        common_steps = np.intersect1d(common_steps, steps)
    if not len(common_steps):
        raise ValueError("所选运行没有共同的 env_steps，无法合并")

    # 每份日志中，共同训练步数对应的行号。
    indices = [np.searchsorted(steps, common_steps) for steps, _ in logs]
    aggregated = {}
    for metric in METRICS:
        if metric in OPTIONAL_METRICS:
            missing_count = sum(metric not in metrics for _, metrics in logs)
            if missing_count:
                print(
                    f"跳过 {metric}：所选 {len(logs)} 次运行中有 "
                    f"{missing_count} 次缺少该列，需全部运行提供该指标。"
                )
                continue

        # 第 0 维是运行，第 1 维是训练步数，例如 shape=(5, 10000)。
        values = np.stack([
            metrics[metric][index]
            for (_, metrics), index in zip(logs, indices)
        ])

        # 每个点都必须有全部运行的有效值；评估列的 nan 会在这里排除。
        valid = np.isfinite(values).all(axis=0)
        if not np.any(valid):
            raise ValueError(f"{metric} 没有全部运行都有效的共同数据点")
        values = values[:, valid]
        aggregated[metric] = (
            common_steps[valid],
            values.mean(axis=0),
            values.min(axis=0),
            values.max(axis=0),
            # ddof=1：除以运行数减 1，计算跨运行的样本标准差。
            values.std(axis=0, ddof=1),
        )

    return aggregated


def plot_metric(metric, summary, output_dir, num_runs, band="minmax"):
    steps, mean, minimum, maximum, std = summary
    if band == "minmax":
        lower, upper = minimum, maximum
        band_label = "Min-max"
        title = "mean and min-max"
        filename = f"{metric}.png"
    elif band == "std":
        lower, upper = mean - std, mean + std
        band_label = "±1 SD"
        title = "mean ± standard deviation"
        filename = f"{metric}_std.png"
    else:
        raise ValueError(f"未知的阴影类型：{band}")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.fill_between(
        steps, lower, upper,
        color="tab:blue", alpha=0.2, label=band_label,
    )
    ax.plot(
        steps, mean,
        color="tab:blue", linewidth=1.5,
        marker="o" if len(steps) == 1 else None,
        label=f"Mean ({num_runs} runs)",
    )

    # 先在原始数值上计算统计量，再设置对数坐标。
    # mean - std 可能小于等于 0，此时使用线性坐标，完整展示阴影。
    if metric == "grad_norm" and np.all(lower > 0):
        ax.set_yscale("log")
    if metric == "approx_kl":
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)

    ax.set_title(f"{METRICS[metric]}: {title}")
    ax.set_xlabel("Environment steps")
    ylabel = METRICS[metric]
    if metric in ("mu_clip_rate", "action_clip_rate"):
        ylabel += " (fraction)"
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    image_path = output_dir / filename
    fig.savefig(image_path, dpi=200)
    plt.close(fig)
    print(f"已保存：{image_path}（{len(steps)} 个共同有效点）")


def main():
    # 训练目录名以 YYYY-MM-DD_HH-MM-SS 开头，按名称排序就是时间顺序。
    # 仅选择含训练 CSV 的目录，避免把聚合图片目录选进来。
    run_dirs = sorted(
        (
            path for path in RUNS_DIR.iterdir()
            if path.is_dir() and (path / "training_log.csv").is_file()
        ),
        key=lambda path: path.name,
    )
    if len(run_dirs) < NUM_RUNS:
        raise ValueError(
            f"需要至少 {NUM_RUNS} 个包含 training_log.csv 的运行目录，"
            f"目前只有 {len(run_dirs)} 个"
        )
    selected = run_dirs[-NUM_RUNS:]
    print(f"使用最新 {NUM_RUNS} 次运行：")
    for run_dir in selected:
        print(f"  {run_dir.name}")

    logs = [load_log(path / "training_log.csv") for path in selected]
    aggregated = aggregate_logs(logs)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 本次缺失的可选指标不能保留上次聚合的图片，以免误认为本次结果。
    for metric in OPTIONAL_METRICS:
        if metric not in aggregated:
            for filename in (f"{metric}.png", f"{metric}_std.png"):
                stale_image = OUTPUT_DIR / filename
                if stale_image.is_file():
                    stale_image.unlink()
                    print(f"已移除已跳过指标的旧图：{stale_image}")

    for metric, summary in aggregated.items():
        plot_metric(metric, summary, OUTPUT_DIR, len(selected))
        plot_metric(metric, summary, OUTPUT_DIR, len(selected), band="std")

    # 保存来源，便于确认这些图具体合并了哪几次运行。
    (OUTPUT_DIR / "selected_runs.txt").write_text(
        "\n".join(path.name for path in selected) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"绘图失败：{exc}") from exc
