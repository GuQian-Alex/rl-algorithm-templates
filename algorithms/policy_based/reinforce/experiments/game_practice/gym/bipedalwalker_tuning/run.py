"""Bounded, reproducible hyperparameter campaign for the original REINFORCE."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import torch

import core

HERE = Path(__file__).resolve().parent
TZ = ZoneInfo("Asia/Seoul")


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A worker may currently be appending the final line.
            continue
    return rows


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def event(output, kind, **kwargs):
    row = {"time": now(), "event": kind, **kwargs}
    with (Path(output) / "route.jsonl").open("a") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def report(output):
    from report import generate_report
    return generate_report(Path(output))


def score_trial(folder):
    summary = read_json(Path(folder) / "trial.json", {})
    if summary.get("status") not in ("complete", "solved_validation"):
        return None
    rows = read_rows(Path(folder) / "validation.jsonl")
    values = [float(row["mean"]) for row in rows if math.isfinite(float(row["mean"]))]
    return float(np.mean(values[-3:])) if values else None


class Campaign:
    def __init__(self, output, args):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "trials").mkdir()
        (self.output / "snapshots").mkdir()
        self.args = args
        self.started = time.time()
        self.deadline = self.started + args.hours * 3600
        # These proportions are the agreed 15m + 2h / 6h and 45m / 6h.
        self.screen_deadline = self.started + args.hours * 3600 * 2.25 / 6
        self.training_deadline = self.deadline - args.hours * 3600 * .75 / 6
        self.stop_file = self.output / "STOP_TRAINING"
        self.registered = {}
        self.trials = []
        self.protocol = {
            "started_at": now(), "env_name": "BipedalWalker-v3",
            "initial_config": dict(core.DEFAULT_CONFIG),
            "train_seeds": [101, 202, 303],
            "validation_seeds": list(range(50_000, 50_020)),
            "test_seeds": list(range(60_000, 60_100)),
            "demo_seed": 70_000,
            "workers": args.workers, "budget_seconds": args.hours * 3600,
            "screen_steps": args.screen_steps,
            "validation_interval": args.validation_interval,
            "deadline": self.deadline, "training_deadline": self.training_deadline,
            "algorithm": "Original REINFORCE: full episodes, gamma=1, raw Gaussian actions, "
                         "learned log_std, one Adam update per batch, sum(log_prob*RTG)/episode_count; "
                         "no baseline, normalization, clipping, reward shaping, or algorithm switch.",
            "selection": "Screen: average of last three deterministic validation means; "
                         "ties keep earlier configuration. Final: checkpoint with greatest "
                         "deterministic validation mean; ties keep earlier trial.",
            "attainment": "Frozen model deterministic mean >=300 over 100 held-out episodes; "
                          "stochastic score reported separately. Final tests never guide tuning.",
            "step_budget": "Target steps checked at complete-batch boundaries; actual overshoot recorded.",
            "rng": {"initialization": "torch.manual_seed(train_seed), isolated with fork_rng",
                    "training_environment": "(train_seed + 1) * 2**32 + episode_index; episode_index < 2**32",
                    "training_actions": "SeedSequence([20261117, train_seed, 2]); restore torch RNG on resume",
                    "evaluation_actions": "SeedSequence([20261117, environment_seed, 2]); isolated with fork_rng"},
            "versions": {name: importlib.metadata.version(name)
                         for name in ("torch", "numpy", "gymnasium", "matplotlib")},
            "python": sys.version,
            "environment": {"max_episode_steps": 1600, "reward_threshold": 300,
                            "observation_dimensions": 24, "action_dimensions": 4,
                            "action_low": -1, "action_high": 1},
            "source_hashes": {},
        }
        for path in [core.SOURCE_FILE, *sorted(HERE.glob("*.py"))]:
            shutil.copy2(path, self.output / "snapshots" / path.name)
            self.protocol["source_hashes"][path.name] = digest(path)
        write_json(self.output / "protocol.json", self.protocol)
        self.state = {"status": "running", "started_at": now(), "deadline": self.deadline,
                      "stage": "learning_rate", "finalists": [], "selected_trial": None}
        self.save()

    def save(self):
        self.state["updated_at"] = now()
        self.state["elapsed_seconds"] = time.time() - self.started
        write_json(self.output / "campaign.json", self.state)

    def register(self, config, seed, label):
        key = (json.dumps(config, sort_keys=True), seed)
        if key in self.registered:
            return self.registered[key]
        trial_id = f"{len(self.trials)+1:02d}_{label}_seed_{seed}"
        record = {"trial_id": trial_id, "config": dict(config), "seed": seed,
                  "folder": str(self.output / "trials" / trial_id)}
        self.registered[key] = record
        self.trials.append(record)
        return record

    def run_group(self, records, target_steps, deadline, stage, reason, parent=None):
        if time.time() >= deadline or self.stop_file.exists():
            return []
        self.state["stage"] = stage
        self.save()
        context = multiprocessing.get_context("spawn")
        results = []
        tasks = []
        for record in records:
            previous = read_json(Path(record["folder"]) / "trial.json", {})
            if previous.get("status") == "failed":
                continue
            if previous.get("steps", 0) >= target_steps:
                results.append(previous)
                continue
            event(self.output, "trial_start", stage=stage, trial_id=record["trial_id"],
                  config=record["config"], seed=record["seed"], parent=parent,
                  target_steps=target_steps, resume_steps=previous.get("steps", 0), reason=reason)
            tasks.append({**record, "target_steps": target_steps, "deadline": deadline,
                          "validation_interval": self.args.validation_interval,
                          "validation_seeds": self.protocol["validation_seeds"],
                          "stop_file": str(self.stop_file), "early_stop": True})
        if not tasks:
            return results
        with ProcessPoolExecutor(max_workers=min(self.args.workers, len(tasks)), mp_context=context) as pool:
            pending = {pool.submit(core.train_trial, task): task for task in tasks}
            heartbeat = time.time()
            while pending:
                done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    task = pending.pop(future)
                    try:
                        summary = future.result()
                    except Exception as exc:
                        summary = read_json(Path(task["folder"]) / "trial.json", {})
                        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                                       config=task["config"], seed=task["seed"])
                        write_json(Path(task["folder"]) / "trial.json", summary)
                    results.append(summary)
                    event(self.output, "trial_result", stage=stage, trial_id=task["trial_id"],
                          config=task["config"], result=summary)
                    if summary.get("status") == "solved_validation":
                        self.stop_file.write_text("Two consecutive deterministic validations >=300.\n")
                        self.state["stop_reason"] = "validation_target_reached"
                    self.save()
                if time.time() - heartbeat >= 60:
                    progress = []
                    for task in pending.values():
                        summary = read_json(Path(task["folder"]) / "trial.json", {})
                        progress.append({"trial_id": task["trial_id"], "steps": summary.get("steps", 0),
                                         "best": summary.get("best_validation_mean"),
                                         "last": summary.get("last_validation_mean")})
                    event(self.output, "progress", stage=stage, trials=progress,
                          remaining_training_seconds=max(0, self.training_deadline-time.time()))
                    heartbeat = time.time()
                    self.save()
        report(self.output)
        return results

    def rank(self, records):
        scored = [(record, score_trial(record["folder"])) for record in records]
        return sorted([(record, score) for record, score in scored if score is not None],
                      key=lambda item: -item[1])

    def screen(self):
        base = dict(core.DEFAULT_CONFIG)
        records = []
        for lr, label in ((1e-3, "lr_1e3"), (3e-4, "lr_3e4"), (1e-4, "lr_1e4")):
            records.append(self.register({**base, "lr": lr}, 101, label))
        self.run_group(records, self.args.screen_steps, self.screen_deadline, "learning_rate",
                       "从原版配置开始，仅比较学习率 0.001/0.0003/0.0001；检验较小更新是否降低震荡和退化。")
        ranking = self.rank(records)
        if not ranking or self.stop_file.exists():
            return records
        incumbent = ranking[0][0]
        event(self.output, "decision", stage="learning_rate", parent=None,
              trial_id=incumbent["trial_id"], config=incumbent["config"],
              result={r["trial_id"]: s for r, s in ranking},
              decision="按最后三次验证均值的平均值选择学习率；下一步只增加每批轨迹数。")
        for key, value, label, reason in (
            ("batch_num", 80, "batch_80", "只把每批轨迹数从20增至80，检验降低梯度估计噪声的收益；同时记录相同步数下更新次数减少的代价。"),
            ("init_std", .5, "std_05", "只把初始标准差从1.0降至0.5，检验较弱初始探索及更少动作饱和是否帮助学习；之后标准差仍正常学习。"),
            ("hidden_size", [128, 128], "width_128", "最后只增加网络宽度，检验容量收益，避免同时改变优化设置。"),
        ):
            if self.stop_file.exists() or time.time() >= self.screen_deadline:
                break
            challenger = self.register({**incumbent["config"], key: value}, 101, label)
            records.append(challenger)
            self.run_group([challenger], self.args.screen_steps, self.screen_deadline, label,
                           reason, parent=incumbent["trial_id"])
            ranking = self.rank([incumbent, challenger])
            if ranking:
                previous = incumbent
                incumbent = ranking[0][0]
                event(self.output, "decision", stage=label, parent=previous["trial_id"],
                      trial_id=incumbent["trial_id"], config=incumbent["config"],
                      result={r["trial_id"]: s for r, s in ranking},
                      decision="采用同目标步数的验证排名胜出配置；单种子结果作为筛选证据，随后用新种子复核。")
        return records

    def extend(self, screened):
        ranking = self.rank(screened)
        if not ranking or self.stop_file.exists():
            return
        finalists = [record for record, _ in ranking[:2]]
        self.state["finalists"] = [r["trial_id"] for r in finalists]
        self.save()
        event(self.output, "decision", stage="replication", result={r["trial_id"]: s for r, s in ranking},
              decision="保留前两组配置，用101/202/303三个种子复核；按共同目标步数逐轮延长，已有运行从last续训。")
        records = []
        for index, finalist in enumerate(finalists):
            for seed in self.protocol["train_seeds"]:
                records.append(self.register(finalist["config"], seed, f"finalist_{index+1}"))
        target = self.args.screen_steps
        while time.time() < self.training_deadline and not self.stop_file.exists():
            if all(read_json(Path(r["folder"])/"trial.json", {}).get("status") == "failed" for r in records):
                self.state["stop_reason"] = "all_finalists_failed"
                break
            self.run_group(records, target, self.training_deadline, "replication",
                           "固定入选超参数，跨种子增加训练量；不从best回滚，不使用最终测试选择模型。")
            comparisons = []
            for r in records:
                summary = read_json(Path(r["folder"])/"trial.json", {})
                comparisons.append({"trial_id": r["trial_id"], "target_steps": target,
                                    "actual_steps": summary.get("steps", 0),
                                    "status": summary.get("status"), "score": score_trial(r["folder"])})
            event(self.output, "round_result", stage="replication", result=comparisons,
                  decision="完成共同目标步数的运行用于本轮比较；未完成运行单独标注。")
            target += self.args.screen_steps

    def finalize(self):
        self.state["stage"] = "final_evaluation"
        self.save()
        eligible = []
        for trial in self.trials:
            summary = read_json(Path(trial["folder"])/"trial.json", {})
            best = summary.get("best_validation_mean")
            if best is not None and math.isfinite(best) and (Path(trial["folder"])/"best.pt").exists():
                eligible.append((trial, best))
        if not eligible:
            self.state.update(status="failed", stop_reason="no_valid_checkpoint")
            self.save()
            report(self.output)
            return
        selected, _ = max(eligible, key=lambda entry: entry[1])
        final = self.output / "final"
        final.mkdir(exist_ok=True)
        shutil.copy2(Path(selected["folder"])/"best.pt", final/"model.pt")
        write_json(final/"frozen.json", {"selected_trial": selected["trial_id"],
                   "config": selected["config"], "checkpoint_sha256": digest(final/"model.pt"),
                   "frozen_at": now(), "selection_basis": "validation only"})
        self.state["selected_trial"] = selected["trial_id"]
        self.save()
        event(self.output, "model_frozen", stage="final_evaluation", trial_id=selected["trial_id"],
              config=selected["config"], reason="只按验证集选择最佳checkpoint；接下来首次打开独立测试集。")
        result = evaluate(self.output, deadline=self.deadline)
        try:
            replay(self.output, self.protocol["demo_seed"], deadline=self.deadline)
        except Exception as exc:
            write_json(final/"demo_error.json", {"error": str(exc)})
        evaluated = result.get("deterministic", {}).get("n", 0) >= 100
        self.state.update(status="complete" if result["passed"] else ("not_solved" if evaluated else "not_evaluated"),
                          passed=result["passed"], finished_at=now(), stage="finished",
                          stop_reason=self.state.get("stop_reason", "training_budget_exhausted"))
        if not evaluated:
            self.state["stop_reason"] = "evaluation_budget_exhausted"
        self.save()
        event(self.output, "campaign_complete", stage="finished", result=result,
              decision=("独立测试达标。" if result["passed"] else
                        "独立测试未达标；交付最好模型与完整证据。" if evaluated else
                        "预算内未完成100局独立测试，尚未验收；不据部分分数判断成功或失败。"))
        report(self.output)


def evaluate(output, deadline=None):
    output = Path(output)
    protocol = read_json(output/"protocol.json")
    frozen = read_json(output/"final/frozen.json")
    checkpoint = output/"final/model.pt"
    if digest(checkpoint) != frozen["checkpoint_sha256"]:
        raise RuntimeError("Frozen checkpoint hash mismatch")
    results = {}
    for name, deterministic in (("deterministic", True), ("stochastic", False)):
        try:
            stats = core.evaluate_checkpoint(checkpoint, protocol["test_seeds"],
                                             deterministic=deterministic, deadline=deadline)
        except core.DeadlineReached:
            results["error"] = f"Budget expired during {name} evaluation; no incomplete score accepted."
            break
        stats["episodes_ge_300"] = sum(value >= 300 for value in stats["returns"])
        results[name] = stats
    reproduced = None
    if "deterministic" in results:
        try:
            check = core.evaluate_checkpoint(checkpoint, protocol["test_seeds"][:3],
                                             deterministic=True, deadline=deadline)
            reproduced = check["returns"] == results["deterministic"]["returns"][:3]
            if not reproduced:
                raise AssertionError("Checkpoint reload did not reproduce deterministic returns")
        except core.DeadlineReached:
            pass
    deterministic_stats = results.get("deterministic", {})
    result = {"checkpoint": "final/model.pt", "selected_trial": frozen["selected_trial"],
              "evaluated_at": now(), "threshold": 300, "reload_reproduced": reproduced,
              "passed": deterministic_stats.get("n", 0) >= 100 and deterministic_stats["mean"] >= 300,
              **results}
    write_json(output/"final/evaluation.json", result)
    return result


def replay(output, seed=70_000, deadline=None):
    import gymnasium as gym
    from PIL import Image
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    output = Path(output)
    checkpoint = output/"final/model.pt"
    frozen = read_json(output/"final/frozen.json")
    if digest(checkpoint) != frozen["checkpoint_sha256"]:
        raise RuntimeError("Frozen checkpoint hash mismatch")
    agent, _ = core.load_checkpoint(checkpoint)
    env = gym.make("BipedalWalker-v3", render_mode="rgb_array")
    frames = []
    total = 0.
    length = 0
    try:
        obs, _ = env.reset(seed=seed)
        while True:
            core.check_stop(deadline=deadline)
            if length % 5 == 0:
                frames.append(Image.fromarray(env.render()).resize((300, 200)))
            with torch.no_grad():
                action = agent.policy(torch.as_tensor(obs, dtype=torch.float32)).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            length += 1
            if terminated or truncated:
                frames.append(Image.fromarray(env.render()).resize((300, 200)))
                break
    finally:
        env.close()
    destination = output/"final"/f"demo_seed_{seed}.gif"
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=100, loop=0)
    write_json(destination.with_suffix(".json"), {"seed": seed, "return": total, "length": length,
               "deterministic": True, "fps": 10, "selection": "fixed seed; not cherry-picked"})
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run")
    run.add_argument("--output", required=True)
    run.add_argument("--hours", type=float, default=6)
    run.add_argument("--workers", type=int, default=6)
    run.add_argument("--screen-steps", type=int, default=1_000_000)
    run.add_argument("--validation-interval", type=int, default=100_000)
    for name in ("evaluate", "report", "replay"):
        sub = subs.add_parser(name)
        sub.add_argument("output")
        if name == "replay":
            sub.add_argument("--seed", type=int, default=70_000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "run":
        if args.hours <= 0 or args.workers < 1 or args.screen_steps < 1 or args.validation_interval < 1:
            parser.error("Budget, workers and step intervals must be positive")
        campaign = Campaign(args.output, args)
        try:
            screened = campaign.screen()
            campaign.extend(screened)
            campaign.finalize()
        except BaseException as exc:
            campaign.stop_file.write_text("Campaign interrupted.\n")
            campaign.state.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            campaign.save()
            (campaign.output/"error.txt").write_text(traceback.format_exc())
            try:
                report(campaign.output)
            except Exception:
                pass
            raise
    elif args.command == "report":
        print(report(args.output))
    elif args.command == "evaluate":
        print(json.dumps(evaluate(args.output), ensure_ascii=False))
        report(args.output)
    else:
        print(replay(args.output, args.seed))


if __name__ == "__main__":
    main()
