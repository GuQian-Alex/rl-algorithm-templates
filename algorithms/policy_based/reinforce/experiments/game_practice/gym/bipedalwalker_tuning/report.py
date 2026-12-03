"""Read-only analysis of recorded BipedalWalker tuning experiments.

Report generation writes derived artifacts only. It never trains, selects a new
checkpoint from test scores, or changes the source logs. Incomplete and failed
trials remain visible, including when this is called while a campaign is active.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import numpy as np


STATUS_LABELS = {
    "complete": "本阶段预算完成",
    "completed": "已完成",
    "running": "运行中",
    "deadline": "到达时间上限",
    "solved_validation": "验证达标，待独立测试",
    "failed": "失败",
    "not_solved": "独立测试未达标",
    "missing": "尚无状态记录",
}
CONFIG_KEYS = ("lr", "batch_num", "init_std", "hidden_size")
STAGE_LABELS = {
    "learning_rate": "学习率筛选", "batch_80": "每批轨迹数筛选",
    "std_05": "初始探索标准差筛选", "width_128": "网络宽度筛选",
    "replication": "多种子复核与延长", "final_evaluation": "冻结模型及独立测试",
    "finished": "实验结束",
}
EVENT_LABELS = {
    "trial_start": "开始试验", "trial_result": "试验结果", "decision": "调整决定",
    "round_result": "共同预算复核", "model_frozen": "冻结模型",
    "campaign_complete": "实验结束",
}


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fmt(value, digits=2):
    number = _finite(value)
    return "—" if number is None else f"{number:,.{digits}f}"


def _json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path, warnings):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            # A concurrent writer may not have finished the last line. Do not
            # silently ignore malformed records in the middle of an experiment.
            if index == len(lines) - 1 and not text.endswith("\n"):
                warnings.append(f"{path.name} 的最后一行尚未写完，本次报告暂不读取。")
            else:
                raise
    return records


def _csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cell(value):
    if value is None:
        return "—"
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value.replace("|", "\\|").replace("\n", "<br>")


def _config_text(config):
    if not isinstance(config, dict):
        return _cell(config)
    parts = []
    for key in CONFIG_KEYS:
        if key in config:
            parts.append(f"{key}={config[key]}")
    return ", ".join(parts) if parts else "—"


def _load_trials(output, warnings):
    records = []
    for folder in sorted((output / "trials").glob("*")):
        if not folder.is_dir():
            continue
        stored_config = _json(folder / "config.json", {})
        trial = _json(folder / "trial.json", {})
        config = stored_config.get("config", stored_config)
        config = trial.get("config", config)
        validation = _jsonl(folder / "validation.jsonl", warnings)
        # A duplicated checkpoint is not multiple independent validations.
        unique = {}
        for row in validation:
            if _finite(row.get("steps")) is not None:
                unique[int(row["steps"])] = row
        validation = [unique[key] for key in sorted(unique)]
        last_three = [_finite(row.get("mean")) for row in validation[-3:]]
        last_three = [value for value in last_three if value is not None]
        status = trial.get("status", "missing")
        records.append({
            "id": folder.name,
            "seed": trial.get("seed", stored_config.get("seed")),
            "config": config,
            "status": status,
            "trial": trial,
            "training": _csv(folder / "training.csv"),
            "validation": validation,
            "last_three_validation_mean": float(np.mean(last_three)) if last_three else None,
            "last_three_validation_count": len(last_three),
            "ranking_eligible": status == "complete",
            "error": trial.get("error"),
        })
    return records


def _stats(entry):
    if not isinstance(entry, dict):
        return {}
    return entry.get("summary", entry)


def _test_summary(evaluation):
    deterministic = _stats(evaluation.get("deterministic", {}))
    stochastic = _stats(evaluation.get("stochastic", {}))
    threshold = _finite(evaluation.get("threshold", 300)) or 300.0
    mean = _finite(deterministic.get("mean"))
    count = _finite(deterministic.get("n"))
    passed = (evaluation.get("passed") is True and count is not None
              and count >= 100 and mean is not None and mean >= threshold)
    complete = count is not None and count >= 100 and mean is not None
    return {"complete": complete, "passed": passed, "threshold": threshold,
            "deterministic": deterministic, "stochastic": stochastic,
            "checkpoint": evaluation.get("checkpoint"),
            "selected_trial": evaluation.get("selected_trial"),
            "error": evaluation.get("error")}


def _passing_episodes(stats, threshold):
    returns = stats.get("returns")
    if isinstance(returns, list):
        return sum(value is not None and value >= threshold
                   for value in (_finite(item) for item in returns))
    return stats.get("episodes_ge_300", stats.get("passing_episodes", stats.get("pass_count")))


def _plot_style():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bipedalwalker-tuning-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"):
        if family in fonts:
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.18,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.dpi": 150})
    return plt


def _pairs(rows, xkey, ykey):
    pairs = [(_finite(row.get(xkey)), _finite(row.get(ykey))) for row in rows]
    return [(x, y) for x, y in pairs if x is not None and y is not None]


def _smooth(values, window=10):
    values = np.asarray(values, dtype=float)
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - window)
    return (cumulative[end] - cumulative[start]) / (end - start)


def _plot_curves(output, trials, threshold, plt):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    colors = plt.get_cmap("tab20")
    for index, trial in enumerate(trials):
        color = colors(index % 20)
        label = f"{trial['id']} (seed {trial['seed']})"
        for column, xkey, scale in ((0, "steps", 1e6), (1, "wall_seconds", 3600)):
            train = _pairs(trial["training"], xkey, "return_mean")
            if train:
                x, y = np.asarray(train, dtype=float).T
                axes[0, column].plot(x / scale, y, color=color, alpha=0.12, linewidth=0.6)
                axes[0, column].plot(x / scale, _smooth(y), color=color, linewidth=1.3, label=label)
            validation = _pairs(trial["validation"], xkey, "mean")
            if validation:
                x, y = np.asarray(validation, dtype=float).T
                axes[1, column].plot(x / scale, y, color=color, marker=".",
                                     markersize=3, linewidth=1.3, label=label)
    for row in range(2):
        for column in range(2):
            ax = axes[row, column]
            ax.axhline(threshold, color="#555555", linestyle="--", linewidth=1)
            ax.set_xlabel("累计训练环境步数 / 百万" if column == 0 else "该实验累计墙钟时间 / 小时")
            ax.set_ylabel("平均回报")
            ax.set_title("训练回报：10 次更新滑动均值，淡线为原值" if row == 0
                         else "固定验证集：均值动作，未经平滑")
            if not any(trial["training"] if row == 0 else trial["validation"] for trial in trials):
                ax.text(0.5, 0.5, "尚无记录", transform=ax.transAxes, ha="center", va="center")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(3, len(handles)), fontsize=8)
    fig.suptitle("BipedalWalker：原版 REINFORCE 调参过程\n虚线为 300 分；验证分数不是最终独立测试成绩", fontsize=13)
    fig.savefig(output / "curves.png")
    plt.close(fig)


def _plot_configs(output, trials, plt):
    headers = ["实验 / 训练种子", "学习率", "每批局数", "初始 std", "隐藏层", "实际步数", "状态"]
    body = []
    for trial in trials:
        config, state = trial["config"], trial["trial"]
        body.append([f"{trial['id']} / {trial['seed']}", str(config.get("lr", "—")),
                     str(config.get("batch_num", "—")), str(config.get("init_std", "—")),
                     str(config.get("hidden_size", "—")), _fmt(state.get("steps"), 0),
                     STATUS_LABELS.get(trial["status"], trial["status"])])
    if not body:
        body = [["尚无实验记录", "—", "—", "—", "—", "—", "—"]]
    fig, ax = plt.subplots(figsize=(15, max(3, 0.42 * (len(body) + 2))))
    ax.axis("off")
    table = ax.table(cellText=body, colLabels=headers, cellLoc="left", loc="center",
                     colWidths=[0.33, 0.08, 0.08, 0.08, 0.12, 0.10, 0.21])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e0e8")
        if row == 0:
            cell.set_facecolor("#183b56")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f0f5f9" if row % 2 else "white")
    ax.set_title("所有尝试的配置与状态（失败、未完成均保留）", pad=18, fontsize=14)
    fig.savefig(output / "hyperparameters.png", bbox_inches="tight")
    plt.close(fig)


def _result_lines(entry):
    """Render scientific outcomes, not the machine bookkeeping around them."""
    result, kind = entry.get("result"), entry.get("event")
    if result is None:
        return []
    if isinstance(result, dict) and (kind == "trial_result" or "status" in result):
        status = result.get("status", "unknown")
        sentence = (f"**观察结果：** {STATUS_LABELS.get(status, status)}；实际训练 {_fmt(result.get('steps'), 0)} 步；"
                    f"最后验证均值 {_fmt(result.get('last_validation_mean'))}，"
                    f"最好验证均值 {_fmt(result.get('best_validation_mean'))}；"
                    f"训练耗时 {_fmt(result.get('train_seconds'), 1)} 秒，"
                    f"验证耗时 {_fmt(result.get('validation_seconds'), 1)} 秒。")
        lines = [sentence, ""]
        if result.get("error"):
            lines.extend([f"失败原因：{_cell(result['error'])}。", ""])
        return lines
    if kind == "round_result" and isinstance(result, list):
        lines = ["**观察结果：** 本轮共同目标预算下的各次运行如下；未完成者单独标注。", "",
                 "| 实验 | 目标步数 | 实际步数 | 状态 | 最近验证均值 |",
                 "|---|---:|---:|---|---:|"]
        for item in result:
            if not isinstance(item, dict):
                continue
            status = item.get("status", "unknown")
            lines.append(f"| {_cell(item.get('trial_id'))} | {_fmt(item.get('target_steps'), 0)} | "
                         f"{_fmt(item.get('actual_steps'), 0)} | {STATUS_LABELS.get(status, _cell(status))} | "
                         f"{_fmt(item.get('score'))} |")
        return [*lines, ""]
    if isinstance(result, dict) and "deterministic" in result:
        deterministic = _stats(result.get("deterministic"))
        stochastic = _stats(result.get("stochastic"))
        return [f"**观察结果：** 均值动作 {_fmt(deterministic.get('n'), 0)} 局平均回报 "
                f"{_fmt(deterministic.get('mean'))}，标准差 {_fmt(deterministic.get('std'))}；"
                f"随机采样 {_fmt(stochastic.get('n'), 0)} 局平均回报 {_fmt(stochastic.get('mean'))}。", ""]
    if isinstance(result, dict) and result and all(value is None or _finite(value) is not None for value in result.values()):
        lines = ["**观察结果：** 候选的最近三次验证均值平均如下。", "",
                 "| 实验 | 筛选分数 |", "|---|---:|"]
        lines.extend(f"| {_cell(trial_id)} | {_fmt(score)} |" for trial_id, score in result.items())
        return [*lines, ""]
    if isinstance(result, (str, int, float, bool)):
        return [f"**观察结果：** {_cell(result)}", ""]
    return ["**观察结果：** 已记录；完整事件数据见 `route.jsonl`。", ""]


def _route_lines(route, trials, initial_config):
    configs = {trial["id"]: trial["config"] for trial in trials}
    lines = []
    substantive = [entry for entry in route if entry.get("event") != "progress"]
    for index, entry in enumerate(substantive, 1):
        stage = entry.get("stage", "实验")
        kind = entry.get("event", "记录")
        lines.append(f"### {index}. {_cell(STAGE_LABELS.get(stage, stage))} · {_cell(EVENT_LABELS.get(kind, kind))}")
        lines.append("")
        lines.append(f"时间：{_cell(entry.get('time'))}；实验：{_cell(entry.get('trial_id'))}。")
        lines.append("")
        config = entry.get("config")
        if isinstance(config, dict) and kind != "trial_result":
            parent = entry.get("parent")
            parent_config = parent if isinstance(parent, dict) else configs.get(str(parent), initial_config)
            differences = [f"`{key}`：{parent_config.get(key, '未设置')} → {config[key]}"
                           for key in CONFIG_KEYS if key in config and config[key] != parent_config.get(key)]
            lines.append(f"配置：`{_config_text(config)}`。")
            lines.append("")
            if kind in ("trial_start", "decision"):
                lines.append("相对参考配置的变化：" + ("；".join(differences) if differences else "无，作为对照或重复验证") + "。")
                lines.append("")
            if entry.get("trial_id"):
                configs[entry["trial_id"]] = config
        if kind == "trial_start" and entry.get("target_steps") is not None:
            lines.extend([f"训练预算：从累计 {_fmt(entry.get('resume_steps', 0), 0)} 步开始，"
                          f"训练至 {_fmt(entry['target_steps'], 0)} 步目标；完整批次允许实际步数超额。", ""])
        if entry.get("reason") is not None:
            lines.extend([f"**运行前理由：** {_cell(entry['reason'])}", ""])
        lines.extend(_result_lines(entry))
        if entry.get("decision") is not None:
            lines.extend([f"**下一步决定：** {_cell(entry['decision'])}", ""])
    return lines or ["尚无调参事件记录。", ""]


def generate_report(output: Path) -> Path:
    """Regenerate artifacts from logs without changing trials or checkpoints."""
    output = Path(output).resolve()
    if not output.is_dir():
        raise FileNotFoundError(output)
    warnings = []
    protocol = _json(output / "protocol.json", {})
    campaign = _json(output / "campaign.json", {})
    route = _jsonl(output / "route.jsonl", warnings)
    trials = _load_trials(output, warnings)
    evaluation = _json(output / "final" / "evaluation.json", {})
    test = _test_summary(evaluation)
    selected_id = test.get("selected_trial") or campaign.get("selected_trial")
    selected_trial = next((trial for trial in trials if trial["id"] == selected_id), None)
    selected_status = selected_trial["status"] if selected_trial else None
    test["selected_trial_status"] = selected_status
    generated_at = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    trial_summaries = [{key: trial[key] for key in ("id", "seed", "config", "status", "trial",
                       "last_three_validation_mean", "last_three_validation_count", "ranking_eligible", "error")}
                       for trial in trials]
    summary = {"generated_at": generated_at, "campaign": campaign, "protocol": protocol,
               "final_test": test, "trials": trial_summaries, "route": route, "warnings": warnings,
               "all_trial_steps": sum(_finite(t["trial"].get("steps")) or 0 for t in trials),
               "note": "各进程耗时不可相加作为墙钟时间；最近验证分数不是独立测试结果。"}
    temporary = output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output / "summary.json")

    plt = _plot_style()
    _plot_curves(output, trials, test["threshold"], plt)
    _plot_configs(output, trials, plt)

    if test["passed"]:
        verdict = f"**已通过独立测试验收**：均值动作 {int(test['deterministic']['n'])} 局平均回报 {_fmt(test['deterministic']['mean'])}，达到 {test['threshold']:g} 分。"
    elif test["complete"] and test["deterministic"]["mean"] >= test["threshold"]:
        verdict = ("**验收记录尚未确认通过**：独立测试均值达到数值门槛，"
                   "但评估文件未标记 `passed=true`；应检查评估是否完整，不能直接认定训练成功。")
    elif test["complete"]:
        verdict = f"**未达标**：均值动作 {int(test['deterministic']['n'])} 局平均回报 {_fmt(test['deterministic']['mean'])}；本次验收目标为 {test['threshold']:g} 分。"
    else:
        verdict = "**尚未完成独立测试验收**。当前训练或验证分数不能作为游戏已经训练成功的证据。"
    lines = ["# BipedalWalker 原版 REINFORCE 调参记录", "", verdict, "",
             f"报告生成时间：{generated_at}（Asia/Seoul）。", "",
             "## 实验协议与当前进度", "",
             f"- 环境：`{protocol.get('env_name', 'BipedalWalker-v3')}`，原奖励和时间上限。",
             "- 算法：原版 REINFORCE，gamma=1；完整轨迹 reward-to-go；每批一次 Adam 更新；损失按轨迹数平均。",
             "- 可调项：学习率、每批轨迹数、初始动作标准差、网络宽度。未添加 baseline、归一化或梯度裁剪。",
             f"- 起始配置：`{_config_text(protocol.get('initial_config', {}))}`。",
             f"- 总训练评估预算：{_fmt((_finite(protocol.get('budget_seconds')) or 21600) / 3600, 2)} 小时；并行进程上限：{protocol.get('workers', 6)}。",
             f"- 当前状态：`{campaign.get('status', 'unknown')}`；阶段：`{campaign.get('stage', 'unknown')}`；停止原因：{_cell(campaign.get('stop_reason'))}。",
             f"- 选定实验：`{selected_id or '尚未冻结'}`；所属运行状态：{STATUS_LABELS.get(selected_status, selected_status) or '尚未确定'}。", "",
             "筛选使用相同目标环境步数；完整批次会使实际步数略超出目标。未完成或失败的运行不与完整预算的运行混排。续训保留既有记录，模型选择只使用验证集。", "",
             "最终交付模型单独比较所有已正常保存的 `best.pt`，其所属运行可能后来到达截止时间或失败。选择某个已保存 checkpoint，不表示该运行完成了共同预算，也不表示其配置在完整预算比较中胜出。", "",
             "## 配置与结果", "",
             "“最近验证”是最多最后三次不同 checkpoint 的验证均值平均，仅描述该运行；不同训练预算或训练种子的数字不能直接归因于单个超参数。", "",
             "| 实验 / 种子 | 配置 | 状态 | 实际步数 | 最近验证 | 验证次数 | 最佳验证 | 训练 / 验证耗时（秒） |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for trial in trials:
        state = trial["trial"]
        lines.append(f"| {_cell(trial['id'])} / {trial['seed']} | {_cell(_config_text(trial['config']))} | "
                     f"{STATUS_LABELS.get(trial['status'], _cell(trial['status']))} | {_fmt(state.get('steps'), 0)} | "
                     f"{_fmt(trial['last_three_validation_mean'])} | {trial['last_three_validation_count']} | "
                     f"{_fmt(state.get('best_validation_mean'))} | {_fmt(state.get('train_seconds'), 1)} / {_fmt(state.get('validation_seconds'), 1)} |")
    if not trials:
        lines.append("| 尚无记录 | — | — | — | — | — | — | — |")
    lines.extend(["", "![配置和状态](hyperparameters.png)", "", "![训练与验证曲线](curves.png)", "",
                  "## 按时间顺序的调参路线", "",
                  "以下理由来自实验启动前的日志；观察结果和下一步决定来自完成后的日志。计划不等于已经执行的实验，失败尝试也保留。纯进度心跳省略，原始记录仍保存在 route.jsonl。", ""])
    lines.extend(_route_lines(route, trials, protocol.get("initial_config", {})))
    lines.extend(["## 最终独立测试", "", verdict, "",
                  "| 动作方式 | 局数 | 平均回报 | 标准差 | 最低回报 | 最高回报 | ≥300 分局数 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for mode, label in (("deterministic", "均值动作（主验收）"), ("stochastic", "高斯随机采样（补充）")):
        stats = test[mode]
        lines.append(f"| {label} | {_fmt(stats.get('n'), 0)} | {_fmt(stats.get('mean'))} | "
                     f"{_fmt(stats.get('std'))} | {_fmt(stats.get('min'))} | {_fmt(stats.get('max'))} | "
                     f"{_fmt(_passing_episodes(stats, test['threshold']), 0)} |")
    lines.extend(["", "最终测试种子不参与调参或 checkpoint 选择。均值动作达标不代表带探索噪声的随机策略也达标。", ""])
    if test.get("checkpoint"):
        lines.extend([f"冻结模型：`{test['checkpoint']}`。", ""])
    if selected_trial:
        state = selected_trial["trial"]
        lines.extend([f"该模型来自 `{selected_id}` 的已正常保存 `best.pt`，所属运行状态为"
                      f" **{STATUS_LABELS.get(selected_status, selected_status)}**；"
                      f"所选 checkpoint 的训练步数为 {_fmt(state.get('best_steps'), 0)}，"
                      f"验证平均回报为 {_fmt(state.get('best_validation_mean'))}。", ""])
        if selected_status in ("deadline", "failed"):
            lines.extend(["该运行未完成本阶段训练预算，最终模型使用其此前正常保存的验证最佳 checkpoint。"
                          "这是已保存模型的验证选优，不能解读为该配置在完整预算对照中胜出。", ""])
    for gif in sorted((output / "final").glob("*.gif")):
        lines.extend([f"![固定独立种子的演示]({gif.relative_to(output).as_posix()})", ""])
    failures = [trial for trial in trials if trial["status"] == "failed" or trial.get("error")]
    if failures or test.get("error") or warnings:
        lines.extend(["## 异常与未完成项", ""])
        for trial in failures:
            lines.append(f"- `{trial['id']}`：{_cell(trial.get('error') or trial['trial'].get('stop_reason', '见 error.txt'))}。")
        if test.get("error"):
            lines.append(f"- 最终测试：{_cell(test['error'])}。")
        lines.extend(f"- {warning}" for warning in warnings)
        lines.append("")
    lines.extend(["## 复现与数据位置", "",
                  "- `protocol.json`：固定协议、版本和源码指纹；`campaign.json`：总进度。",
                  "- `route.jsonl`：完整的事前理由、事后结果与决策；`summary.json`：机器可读汇总。",
                  "- `trials/<实验>/config.json`：配置；`training.csv`、`validation.jsonl`：原始记录。",
                  "- `trials/<实验>/best.pt`：验证最佳模型；`last.pt`：续训用最新完整更新状态。",
                  "- `final/evaluation.json`：冻结模型在独立测试集上的原始结果。",
                  "", "本报告是所记录配置和随机种子的实测结果；未测试的配置、额外训练时长或算法改动不在结论范围内。", ""])
    destination = output / "REPORT.md"
    temporary = output / "REPORT.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(generate_report(args.output))
