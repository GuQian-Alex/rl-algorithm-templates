"""Summarize the completed stage-2 runs without retraining or reselecting checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(root):
    read = lambda name: json.loads((root / name).read_text(encoding="utf-8"))
    config = read("config.json")
    frozen = read("frozen.json")
    assert read("complete.json") == {"verified": True, "runs": 15}
    assert not config["smoke"] and config["steps"] == 102400 and len(config["eval_seeds"]) == 50
    seeds = config["seeds"]
    results = {}
    for arm in ("scratch", "bc189", "bc6"):
        rows = []
        for seed in seeds:
            file = root / f"{arm}_{seed}.jsonl"
            data = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
            assert [x["steps"] for x in data] == list(range(0, 102401, 1024))
            assert (root / f"{arm}_{seed}_final.pt").is_file()
            evals = [x for x in data if "det" in x]
            steps = np.asarray([x["steps"] for x in evals])
            assert all(len(x["det"]) == 50 and np.isfinite(x["det"]).all() for x in evals)
            start = np.array(evals[0]["det"])
            end = np.array(evals[-1]["det"])
            curve = np.array([np.mean(x["det"]) for x in evals])
            initial_sampled = float(np.mean(evals[0]["sampled"]))
            final_sampled = float(np.mean(evals[-1]["sampled"]))
            if arm != "scratch":
                assert start.tolist() == frozen[arm]["det"]
                assert evals[0]["sampled"] == frozen[arm]["sampled"][str(seed)]
            early = np.flatnonzero((steps > 0) & (steps <= 20480))
            low = int(early[np.argmin(curve[early])])
            lowscore = float(curve[low] - curve[0])
            recovery = np.flatnonzero((steps > steps[low]) & (curve >= curve[0] - 10))
            first = np.flatnonzero(curve >= -200)
            bad = (start >= -200) & (end < -200)
            good = (start < -200) & (end >= -200)
            rows.append(dict(seed=seed, start=float(curve[0]), end=float(curve[-1]),
                             noise_delta=initial_sampled - float(curve[0]),
                             end_sampled=final_sampled, end_sampled_minus_det=final_sampled-float(curve[-1]),
                             auc_per_step=float(np.trapezoid(curve, steps) / steps[-1]),
                             late=float(curve[-3:].mean()), early_min_delta=lowscore,
                             early_low_step=int(steps[low]),
                             recovery_step=int(steps[recovery[0]]) if lowscore < -10 and len(recovery) else None,
                             first_minus_200=int(steps[first[0]]) if len(first) else None,
                             flips_lost=int(bad.sum()), flips_gained=int(good.sum()),
                             eval_steps=steps.tolist(), curve=curve.tolist()))
        results[arm] = rows
    return results


def write_report(results, path):
    names = {"scratch": "从零 PPO", "bc189": "第 189 轮 BC→PPO", "bc6": "第 6 轮 BC→PPO"}
    avg = lambda rows, key: np.mean([r[key] for r in rows])
    lines = ["# Pendulum BC→RLFT：原环境三组对照", "",
             "## 三组怎么比？", "",
             "冻结 BC（两版）、从零 PPO、BC→PPO（两版）。在线训练均为 5 个配对种子、每种子 102,400 步；原环境 g=10，统一 50 个正式评估起点。冻结 BC 不做在线更新，基线在整个步数区间保持常数。", "",
             "## 哪组更早学会、最后哪组更好？", "",
             "| 组别 | 第 0 步均分 | 末次均分 | 末三次均分 | 全程平均回报（曲线面积/步数） | 末次达到 −200 的种子 |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, rows in results.items():
        if arm != "scratch":
            frozen = avg(rows, "start")
            lines.append(f"| 冻结 {arm} | {frozen:.2f} | {frozen:.2f} | {frozen:.2f} | {frozen:.2f} | {sum(r['start'] >= -200 for r in rows)}/5 |")
        lines.append(f"| {names[arm]} | {avg(rows,'start'):.2f} | {avg(rows,'end'):.2f} | {avg(rows,'late'):.2f} | {avg(rows,'auc_per_step'):.2f} | {sum(r['end'] >= -200 for r in rows)}/5 |")
    lines += ["", "## 是开探索就掉分，还是更新后才变差？", "",
              "零步噪声差是同权重下采样减确定性；前段低点是在前 20,480 步评估中最低的确定性均分减零步确定性均分。恢复定义为低点之后首次评估回到原均分减 10 分以内；未跌超过 10 分不判作需要恢复。", "",
              "| BC 版 | 种子 | 零步噪声差 | 前段低点相对零步 | 低点步数 | 恢复步数 | 末次确定性回报 | 第一次均分到 −200（步） | 末次丢失/新增达标起点 |",
              "|---|---:|---:|---:|---:|---|---:|---|---:|"]
    for arm in ("bc189", "bc6"):
        for r in results[arm]:
            rec = "不适用" if r["early_min_delta"] >= -10 else r["recovery_step"] or "未恢复"
            first = r["first_minus_200"] if r["first_minus_200"] is not None else "未达到"
            lines.append(f"| {arm} | {r['seed']} | {r['noise_delta']:+.2f} | {r['early_min_delta']:+.2f} | {r['early_low_step']} | {rec} | {r['end']:.2f} | {first} | {r['flips_lost']}/{r['flips_gained']} |")
    lines += ["", "## 相同预算下，微调相对冻结和从零分别怎样？", ""]
    for arm in ("bc189", "bc6"):
        rows = results[arm]
        delta = [r["end"] - r["start"] for r in rows]
        dif = [r["auc_per_step"] - s["auc_per_step"] for r,s in zip(rows,results["scratch"],strict=True)]
        lines.append(f"- {names[arm]}：末次相对冻结平均 {np.mean(delta):+.2f} 分，{sum(x>0 for x in delta)}/5 个种子更高；全程相对从零平均 {np.mean(dif):+.2f} 分。")
    lines += ["", "这里只检验原环境及这套 PPO 配置。相同权重的采样差不是策略遗忘；确定性回报在更新后下降才是退化的证据，但不单独证明原因。这一轮不推断其他任务或更长预算。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    a = p.parse_args()
    result = summarize(a.run)
    (a.run / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(result, a.run / "stage2_report.md")
    print(a.run / "stage2_report.md")

