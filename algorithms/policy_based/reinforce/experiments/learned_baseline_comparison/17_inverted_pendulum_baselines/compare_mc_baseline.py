"""Paired MC vs one-step TD critic targets, with both original actor losses."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core
import run as runner

VARIANTS = ["baseline", "rtg_baseline"]


def mc_targets(_critic, batch):
    # No bootstrap, including the time limit. Gamma stays at 1.
    return core.reward_to_go(batch["rewards"])


def train_mc(task):
    original = core.td_targets
    core.td_targets = mc_targets
    try:
        return runner.train_trial(task)
    finally:
        core.td_targets = original


def compare(td, mc, protocol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    evidence = {}
    for variant, (curve, paired) in zip(VARIANTS, axes):
        rows = []
        curves = {"TD": [], "MC": []}
        for seed in protocol["seeds"]:
            name = f"{variant}_seed_{seed}"
            row = {"seed": seed}
            for mode, root in (("TD", td), ("MC", mc)):
                p = root / name
                trials = runner.read_json(p / "trial.json")
                assert trials["status"] == "complete" and trials["episodes"] == protocol["episodes"]
                with (p / "training.csv").open() as f:
                    training = list(csv.DictReader(f))
                assert [int(x["episode"]) for x in training] == list(range(1, protocol["episodes"] + 1))
                assert sum(int(x["length"]) for x in training) == trials["env_steps"]
                evaluation = runner.read_json(p / "test.json")
                assert evaluation["reload_reproduced"]
                last = evaluation["last"]
                row[mode] = {
                    "stochastic": last["stochastic"]["summary"]["mean"],
                    "deterministic": last["deterministic"]["summary"]["mean"],
                    "steps": trials["env_steps"], "first_pass_steps": trials["first_pass_steps"],
                    "truncations": sum(x["truncated"] == "True" for x in training),
                }
                probe_file = p / "gradient_probe.json"
                if mode == "TD" and variant == "baseline" and not probe_file.exists():
                    probe_file = td.parent / "control" / name / "gradient_probe.json"
                if probe_file.exists():
                    probe = runner.read_json(probe_file)
                    row[mode]["variance_ratio"] = probe["variance_ratio"]
                    row[mode]["probe_trajectories"] = probe["trajectory_count"]
                v = [json.loads(line) for line in (p / "validation.jsonl").read_text().splitlines()]
                curves[mode].append((np.array([r["env_steps"] for r in v]), np.array([r["mean"] for r in v])))
                assert len(last["stochastic"]["episodes"]) == len(protocol["test_seeds"])
            rows.append(row)
        limit = min(x[-1] for c in curves.values() for x, _ in c)
        grid = np.linspace(0, limit, 501)
        name = "Reward-to-go actor" if variant == "rtg_baseline" else "Full-return actor"
        means = {}
        for mode, color in (("TD", "tab:blue"), ("MC", "tab:orange")):
            aligned = np.array([y[np.searchsorted(x, grid, side="right") - 1] for x, y in curves[mode]])
            mean = aligned.mean(axis=0)
            means[mode] = float(np.sum((mean[:-1] + mean[1:]) * np.diff(grid) * .5) / limit)
            curve.plot(grid, mean, label=mode, color=color)
        curve.set(title=name, xlabel="Environment steps (shared range)", ylabel="Mean validation return", ylim=(0, 1050))
        curve.legend()
        for row in rows:
            paired.plot([0, 1], [row[m]["stochastic"] for m in ("TD", "MC")], "o-", label=str(row["seed"]))
        paired.set(xticks=[0, 1], xticklabels=["TD", "MC"], ylabel="Final test return", ylim=(0, 1050))
        paired.axhline(950, color="0.55", linewidth=.8, linestyle=":")
        paired.legend(title="Seed", fontsize=8)
        evidence[variant] = {"rows": rows, "shared_steps": int(limit), "auc_per_step": means}
    fig.savefig(mc / "td_vs_mc.png", dpi=170)
    runner.write_json(mc / "comparison.json", evidence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("td", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    td, out = args.td.resolve(), args.output.resolve()
    torch.set_num_threads(1)
    protocol = runner.read_json(td / "protocol.json")
    runner.verify_sources(protocol)
    original = runner.read_json(td / "frozen_models.json")["sha256"]
    for name, digest in original.items():
        assert runner.digest(td / name) == digest
    protocol.update(variants=VARIANTS, probe_variants=VARIANTS, critic_target="MC reward-to-go, gamma=1, no bootstrap", workers=args.workers)
    if args.smoke:
        protocol.update(seeds=[101], episodes=3, validation_interval=1,
                        validation_seeds=protocol["validation_seeds"][:2],
                        test_seeds=protocol["test_seeds"][:3], probe_seeds=protocol["probe_seeds"][:2])
    # Hand-check nonconstant rewards and confirm the MC target never queries V.
    rewards = torch.tensor([2., 3., -1.])
    assert torch.equal(mc_targets(None, {"rewards": rewards}), torch.tensor([4., 2., -1.]))
    out.mkdir(parents=True, exist_ok=False)
    runner.write_json(out / "protocol.json", protocol)
    tasks = [(str(out), v, s, protocol) for v in VARIANTS for s in protocol["seeds"]]
    trials = runner.execute_tasks(train_mc, tasks, args.workers)
    assert all(t["status"] == "complete" for t in trials), trials
    runner.freeze_models(out, protocol)
    tests = runner.final_evaluation(out, args.workers)
    assert len(tests) == len(tasks) and all(t.get("reload_reproduced") and not t.get("error") for t in tests), tests
    for name, digest in original.items():
        assert runner.digest(td / name) == digest
    if not args.smoke:
        compare(td, out, protocol)
    runner.event("mc_experiment_finished", output=str(out), completed=len(tasks), smoke=args.smoke)


if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    main()
