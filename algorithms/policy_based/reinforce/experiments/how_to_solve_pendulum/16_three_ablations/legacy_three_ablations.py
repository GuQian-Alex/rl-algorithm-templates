"""Three Pendulum ablations against the same REINFORCE recipe."""
import argparse
import csv
import msvcrt
from pathlib import Path
from types import SimpleNamespace
import sys

import gymnasium as gym
import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vanilla_reinforce import evaluate


def global_weights(rewards, gamma=.97, correction=1, epsilon=np.finfo(np.float32).eps, *, mode='standardized', baseline=None):
    assert rewards.ndim==2 and rewards.shape[1]==200
    running=np.zeros(rewards.shape[0],np.float64)
    returns=np.empty(rewards.shape,np.float32)
    for t in range(199,-1,-1):
        running=rewards[:,t].astype(np.float64)+float(gamma)*running
        returns[:,t]=running
    flat=torch.from_numpy(returns.reshape(-1))
    if mode == 'raw':
        return flat
    if baseline is not None:
        flat = flat - baseline
    scale = flat.std(correction=correction) + float(epsilon) if mode != "center" else 1.
    if mode != "scale":
        flat = flat - flat.mean()
    weights = flat / scale
    assert torch.isfinite(weights).all()
    return weights


def update_arrays(actor,optimizer,observations,actions,rewards,config,mode,value=None,value_optimizer=None,microbatch=8192):
    from minimal_study.update import norm
    assert observations.shape==(*rewards.shape,3)
    assert actions.shape==(*rewards.shape,1)
    assert rewards.shape==(config.episodes_per_actor_update,200)
    assert not any([config.C,config.S,config.T,config.G])
    assert config.centering==config.scaling=='update' and config.actor_loss_reduction=='sum'
    obs=torch.from_numpy(observations.reshape(-1,3))
    act=torch.from_numpy(actions.reshape(-1,1))
    baseline = None
    if value is not None:
        # Use the critic from BEFORE seeing this batch's return targets.
        with torch.no_grad():
            baseline = value(obs)
    weights=global_weights(rewards,config.gamma,config.weight_sd_correction,config.weight_sd_epsilon,
                           mode=mode,baseline=baseline)
    before=[p.detach().clone() for p in actor.parameters()]
    optimizer.zero_grad(set_to_none=True)
    loss_total=0.
    for start in range(0,len(weights),microbatch):
        end=min(len(weights),start+microbatch)
        loss=-(actor.log_prob(obs[start:end],act[start:end])*weights[start:end]).sum()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite microbatch loss')
        loss.backward()
        loss_total+=float(loss.detach())
    gradient_norm=norm(actor.parameters(),grad=True)
    if not np.isfinite(gradient_norm):raise FloatingPointError('Nonfinite gradient')
    optimizer.step()
    if value is not None:
        targets = global_weights(rewards, config.gamma, mode='raw')
        value_optimizer.zero_grad(set_to_none=True)
        value_loss = (value(obs) - targets).square().mean()
        if not torch.isfinite(value_loss):
            raise FloatingPointError('Nonfinite value loss')
        value_loss.backward()
        value_optimizer.step()
    if not all(torch.isfinite(p).all() for p in actor.parameters()):raise FloatingPointError('Nonfinite parameter')
    return dict(policy_loss_pre=loss_total,actor_gradient_norm=gradient_norm,
                actor_update_norm=norm([p-b for p,b in zip(actor.parameters(),before)]),
                policy_log_std=actor.log_std.detach().tolist(),actor_steps=1,
                gradient_microbatches=(len(weights)+microbatch-1)//microbatch,
                raw_action_clip_fraction=float(np.mean(np.abs(actions)>2)),
                training_return=float(np.mean(rewards.sum(axis=1))))


def train(seed, target, output, mode):
    # Reuse the historical collector and policy; only the update weights change.
    archive = Path(__file__).resolve().parents[1] / "11_no_value_recipes" / "legacy"
    sys.path[:0] = [str(archive), str(archive / "vendor")]
    from scalable_env import ArrayCollector
    from minimal_study.models import GaussianPolicy, Value

    def rng(role):
        state = np.random.SeedSequence([2026111001, seed, role]).generate_state(1)
        return int(state[0])

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(rng(1))
    actor = GaussianPolicy(initial_log_std=np.log(.5) if mode == "std05" else 0.)
    value = value_optimizer = None
    if mode == "value":
        torch.manual_seed(rng(2))
        value = Value()
        value_optimizer = torch.optim.Adam(value.parameters(), lr=.001, eps=1e-8)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.001, eps=1e-8)
    reset_rng, noise_rng = np.random.default_rng(rng(3)), np.random.default_rng(rng(4))
    config = SimpleNamespace(episodes_per_actor_update=50, C=False, S=False, T=False,
                             G=False, centering="update", scaling="update",
                             actor_loss_reduction="sum", gamma=.97,
                             weight_sd_correction=1, weight_sd_epsilon=np.finfo(np.float32).eps)
    collector = ArrayCollector(50)
    eval_env = gym.make("Pendulum-v1")
    path = output / f"{mode}_seed{seed}.csv"
    checkpoint = path.with_suffix(".pt")
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert saved["seed"] == seed and saved["target"] == target and saved["mode"] == mode
        actor.load_state_dict(saved["actor"])
        optimizer.load_state_dict(saved["optimizer"])
        if value is not None:
            value.load_state_dict(saved["value"])
            value_optimizer.load_state_dict(saved["value_optimizer"])
        reset_rng.bit_generator.state = saved["reset"]
        noise_rng.bit_generator.state = saved["noise"]
        path.write_bytes(saved["csv"])
        start = saved["steps"]
    elif path.exists():
        raise FileExistsError(path)

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if start == 0:
            writer.writerow(["update", "env_steps", "train_return_mean", "eval_return_mean", "grad_norm", "update_norm"])
        for steps in range(start + 10_000, target + 1, 10_000):
            resets = reset_rng.integers(0, 2**32, size=50, dtype=np.uint32)
            noise = noise_rng.standard_normal((50, 200, 1)).astype(np.float32)
            data = collector.collect(actor, resets, noise, actor_version=steps // 10_000 - 1)
            m = update_arrays(actor, optimizer, data["observations"], data["actions"], data["rewards"], config, mode, value, value_optimizer)
            score = evaluate(actor.mean, eval_env) if steps % 200_000 == 0 else float("nan")
            writer.writerow([steps // 10_000, steps, m["training_return"], score, m["actor_gradient_norm"], m["actor_update_norm"]])
            file.flush()
            if steps % 200_000 == 0 or steps == target:
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(dict(seed=seed, mode=mode, target=target, steps=steps, actor=actor.state_dict(),
                                optimizer=optimizer.state_dict(),
                                value=value.state_dict() if value is not None else None,
                                value_optimizer=value_optimizer.state_dict() if value is not None else None,
                                reset=reset_rng.bit_generator.state,
                                noise=noise_rng.bit_generator.state, csv=path.read_bytes()), tmp)
                tmp.replace(checkpoint)
                print(f"{mode} seed={seed}, steps={steps}, mean-action return={score:.2f}", flush=True)
    collector.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--mode", choices=("standardized", "center", "scale", "value", "std05"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10_000_000)
    args = parser.parse_args()
    if args.steps < 10_000 or args.steps % 10_000:
        parser.error("--steps must be a positive multiple of 10000")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    with (args.output / f"{mode}_seed{args.seed}.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        train(args.seed, args.steps, args.output, mode)
    print(f"completed {mode} seed={args.seed}, steps={args.steps}", flush=True)

