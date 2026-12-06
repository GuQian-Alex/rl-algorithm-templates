"""Pendulum stage 2: frozen BC, random PPO, and PPO initialized from two BC students."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.nn.functional import mse_loss

# Reuse the BC network and PPO action distribution from the previous round.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20_bc_ppo_handoff"))
from train_bc import mean_network
from verify_ppo_handoff import PPOActor

SEEDS = (101, 202, 303, 404, 505)
EVAL_POINTS = {0, 1, 2, 4, 8, 16, *range(10, 101, 10)}
ARMS = {"scratch": None, "bc189": "student1_epoch189", "bc6": "student2_epoch6"}


@torch.inference_mode()
def evaluate(actor, seeds, noise_seed=None):
    envs = [gym.make("Pendulum-v1", g=10.0) for _ in seeds]
    try:
        obs = np.stack([env.reset(seed=s)[0] for env, s in zip(envs, seeds)])
        returns = np.zeros(len(envs))
        generator = None if noise_seed is None else torch.Generator().manual_seed(noise_seed)
        for t in range(200):
            x = torch.from_numpy(obs)
            actions = actor.deterministic(x) if generator is None else actor.sample(x, generator)[0]
            rows = [env.step(a) for env, a in zip(envs, actions.numpy())]
            assert all(not row[2] and row[3] == (t == 199) for row in rows)
            obs = np.stack([row[0] for row in rows])
            returns += [row[1] for row in rows]
        return returns.tolist()
    finally:
        for env in envs:
            env.close()


class Rollout:
    def __init__(self, seed):
        self.envs = [gym.make("Pendulum-v1", g=10.0) for _ in range(8)]
        self.obs = np.stack([env.reset(seed=1_000_000 + seed * 16 + i)[0]
                             for i, env in enumerate(self.envs)])
        self.noise = torch.Generator().manual_seed(2_000_000 + seed)

    @torch.no_grad()
    def collect(self, actor, critic):
        rows = []
        for _ in range(128):
            obs = torch.from_numpy(self.obs)
            action, z, logp = actor.sample(obs, self.noise)
            transitions = [env.step(a) for env, a in zip(self.envs, action.numpy())]
            obs2, reward, terminated, truncated, _ = zip(*transitions)
            before_reset = torch.from_numpy(np.stack(obs2))
            terminal = torch.tensor(terminated)
            boundary = torch.tensor(np.logical_or(terminated, truncated))
            rows.append((obs, z, logp, critic(obs).squeeze(-1),
                         torch.tensor(reward, dtype=torch.float32), critic(before_reset).squeeze(-1),
                         terminal, boundary))
            self.obs = np.stack([env.reset()[0] if done else after
                                 for env, done, after in zip(self.envs, boundary.tolist(), obs2)])
        obs, z, logp, v, r, v_next, terminal, boundary = map(torch.stack, zip(*rows))
        adv = gae(r, v, v_next, terminal, boundary)
        return obs.flatten(0, 1), z.flatten(0, 1), logp.flatten(), adv.flatten(), (v + adv).flatten()

    def close(self):
        for env in self.envs:
            env.close()


def gae(reward, value, next_value, terminated, boundary):
    # Bootstrap at a time limit using the final observation, but never recurse across reset.
    delta = reward + .99 * next_value * (~terminated) - value
    advantage = torch.empty_like(delta)
    tail = torch.zeros_like(delta[-1])
    for t in reversed(range(len(delta))):
        tail = delta[t] + .99 * .95 * (~boundary[t]) * tail
        advantage[t] = tail
    return advantage


def update(actor, critic, optimizer, data, shuffle):
    obs, z, old_logp, advantage, target = data
    assert torch.allclose(actor.log_prob(obs, z).detach(), old_logp, atol=1e-4, rtol=1e-5)
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    for _ in range(4):
        for ix in torch.randperm(len(obs), generator=shuffle).split(128):
            log_ratio = actor.log_prob(obs[ix], z[ix]) - old_logp[ix]
            ratio = log_ratio.exp()
            surrogate = torch.minimum(ratio * advantage[ix], ratio.clamp(.8, 1.2) * advantage[ix])
            value_loss = mse_loss(critic(obs[ix]).squeeze(-1), target[ix])
            loss = -surrogate.mean() + .5 * value_loss
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], .5,
                                                  error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        log_ratio = actor.log_prob(obs, z) - old_logp
        ratio = log_ratio.exp()
        return dict(kl=float(((ratio - 1) - log_ratio).mean()),
                    clip_fraction=float(((ratio - 1).abs() > .2).float().mean()),
                    gradient_norm=float(grad), latent_std=float(actor.log_std.exp()),
                    value_loss=float(mse_loss(critic(obs).squeeze(-1), target)))


def actor_for(arm, seed, handoff, manifest):
    torch.manual_seed(seed)
    actor = PPOActor()
    if arm != "scratch":
        info = manifest["students"][ARMS[arm]]
        path = handoff / info["ppo_actor_file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["ppo_actor_sha256"]
        actor.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return actor


def train(arm, seed, handoff, manifest, eval_seeds, output, updates):
    actor = actor_for(arm, seed, handoff, manifest)
    # Matched seed gives all three PPO arms the same initial critic.
    torch.manual_seed(3_000_000 + seed)
    critic = mean_network()
    shuffle = torch.Generator().manual_seed(4_000_000 + seed)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=3e-4)
    collector = Rollout(seed)
    metrics = {}
    try:
        with (output / f"{arm}_{seed}.jsonl").open("x", encoding="utf-8") as log:
            for ix in range(updates + 1):
                if ix:
                    metrics = update(actor, critic, optimizer, collector.collect(actor, critic), shuffle)
                row = dict(update=ix, steps=1024 * ix, **metrics)
                if ix in EVAL_POINTS or ix == updates:
                    row["det"] = evaluate(actor, eval_seeds)
                    row["mean"] = float(np.mean(row["det"]))
                    if ix in (0, updates):
                        row["sampled"] = evaluate(actor, eval_seeds, 5_000_000 + seed)
                    print(arm, seed, ix, round(row["mean"], 2), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "update": updates},
                   output / f"{arm}_{seed}_final.pt")
    finally:
        collector.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Unit check: timeout bootstraps once, termination does not, reset reward never leaks.
    a = gae(torch.tensor([[1.], [2.], [9.]]), torch.zeros(3, 1), torch.ones(3, 1),
            torch.tensor([[False], [True], [False]]), torch.tensor([[True], [True], [False]]))
    torch.testing.assert_close(a[:, 0], torch.tensor([1.99, 2., 9.99]))
    handoff = args.runs / "pendulum-bc-rlft-handoff-v1"
    manifest = json.loads((handoff / "handoff.json").read_text())
    teacher = args.runs / "pendulum-bc-rlft-teacher-v1"
    data = json.loads((teacher / "manifest.json").read_text())
    eval_seeds = data["dev_reset_seeds"][:2] if args.smoke else data["reserved_final_eval_seeds"]
    seeds, updates = ((101,), 1) if args.smoke else (SEEDS, 100)
    assert manifest["passed"] and manifest["update_count"] == 0
    if not args.smoke:
        assert len(eval_seeds) == 50 and set(eval_seeds).isdisjoint(data["dev_reset_seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    spec = dict(seeds=seeds, eval_seeds=eval_seeds, updates=updates, steps=1024 * updates,
                smoke=args.smoke, g=10, gamma=.99, gae_lambda=.95, clip=.2, lr=3e-4,
                rollout=1024, epochs_per_update=4, minibatch=128, entropy_coef=0.0,
                value_loss_coef=.5, max_grad_norm=.5)
    (args.output / "config.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    frozen = {}
    for arm in ("bc189", "bc6"):
        actor = actor_for(arm, seeds[0], handoff, manifest)
        frozen[arm] = dict(det=evaluate(actor, eval_seeds),
                           sampled={s: evaluate(actor, eval_seeds, 5_000_000 + s) for s in seeds})
    (args.output / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    for seed in seeds:
        for arm in ARMS:
            train(arm, seed, handoff, manifest, eval_seeds, args.output, updates)
    for seed in seeds:
        for arm in ARMS:
            history = [json.loads(line) for line in (args.output / f"{arm}_{seed}.jsonl").read_text().splitlines()]
            assert len(history) == updates + 1 and history[-1]["steps"] == updates * 1024
            if arm != "scratch":
                assert history[0]["det"] == frozen[arm]["det"]
                assert history[0]["sampled"] == frozen[arm]["sampled"][seed]
    (args.output / "complete.json").write_text(json.dumps(dict(verified=True, runs=3 * len(seeds))),
                                               encoding="utf-8")
    print(f"Verified {3 * len(seeds)} PPO runs and both frozen baselines.", flush=True)


if __name__ == "__main__":
    main()

