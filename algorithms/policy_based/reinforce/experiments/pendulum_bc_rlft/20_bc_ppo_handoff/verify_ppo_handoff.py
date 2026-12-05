"""Verify BC -> PPO actor transfer at update zero, without fitting anything."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import AffineTransform, TanhTransform

from train_bc import evaluate, mean_network, read_split, student_action


class PPOActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = mean_network()
        # Standard deviation in the latent Gaussian, before squashing to torque.
        self.log_std = nn.Parameter(torch.tensor([math.log(0.3)]))

    def distribution(self, obs):
        return Normal(self.mean(obs), self.log_std.exp())

    def deterministic(self, obs):
        return 2 * torch.tanh(self.mean(obs))

    def sample(self, obs, generator=None):
        dist = self.distribution(obs)
        noise = torch.randn(dist.loc.shape, device=obs.device, dtype=obs.dtype, generator=generator)
        z = dist.loc + dist.scale * noise
        return 2 * torch.tanh(z), z, dist.log_prob(z).sum(-1)

    def log_prob(self, obs, z):
        # At fixed z, the same torque transform cancels in the PPO probability ratio.
        return self.distribution(obs).log_prob(z).sum(-1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def check_handoff(source, actor_file, obs, seeds, noise_seeds, expected_returns):
    bc = mean_network().eval()
    bc.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    actor = PPOActor().eval()
    actor.mean.load_state_dict(bc.state_dict(), strict=True)
    torch.save(actor.state_dict(), actor_file)
    actor.load_state_dict(torch.load(actor_file, map_location="cpu", weights_only=True))
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    assert torch.equal(student_action(bc, obs), actor.deterministic(obs))
    assert torch.allclose(actor.log_std.exp(), torch.tensor([0.3]))

    det = evaluate(actor.deterministic, seeds)
    assert np.array_equal(det, expected_returns)
    sampled = []
    for seed in noise_seeds:
        generator = torch.Generator().manual_seed(seed)
        sampled.append(evaluate(lambda x: actor.sample(x, generator)[0], seeds))
    sampled = np.array(sampled)

    # Check the stored latent and its log-prob, including a changed distribution.
    sample_obs = obs[:256]
    a, z, old_logp = actor.sample(sample_obs, torch.Generator().manual_seed(7))
    assert a.abs().max() <= 2 and torch.isfinite(old_logp).all()
    assert torch.equal((actor.log_prob(sample_obs, z) - old_logp).exp(),
                       torch.ones_like(old_logp))
    old = actor.distribution(sample_obs)
    old = Normal(old.loc.double(), old.scale.double())
    new = Normal(old.loc + 0.05, old.scale * 1.1)
    z = z.double()
    torque = 2 * torch.tanh(z)
    transforms = [TanhTransform(), AffineTransform(0, 2)]
    latent_ratio = new.log_prob(z) - old.log_prob(z)
    torque_ratio = (TransformedDistribution(new, transforms).log_prob(torque)
                    - TransformedDistribution(old, transforms).log_prob(torque))
    ratio_error = (latent_ratio - torque_ratio).abs().max().item()
    assert ratio_error < 1e-8
    assert all(torch.equal(v, before[k]) for k, v in actor.state_dict().items())

    return dict(bc_checkpoint=source.as_posix(), bc_sha256=sha(source),
                ppo_actor_file=actor_file.name, ppo_actor_sha256=sha(actor_file),
                fixed_observations=len(obs), max_deterministic_action_error=0,
                unchanged_ratio=1, transformed_log_ratio_max_error=ratio_error,
                deterministic_mean=float(det.mean()), sampled_mean=float(sampled.mean()),
                sampled_minus_deterministic=float(sampled.mean() - det.mean()),
                deterministic_at_least_minus_200=int((det >= -200).sum()),
                sampled_at_least_minus_200=int((sampled >= -200).sum()),
                deterministic_returns=det.tolist(), sampled_returns=sampled.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    data = args.runs / "pendulum-bc-rlft-teacher-v1"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    assert sha(data / "validation.npz") == manifest["sha256"]["validation.npz"]
    obs, _, _ = read_split(data / "validation.npz")
    seeds = manifest["dev_reset_seeds"]
    assert len(seeds) == 30 and set(seeds).isdisjoint(manifest["reserved_final_eval_seeds"])
    noise_seeds = [41000, 41001, 41002]
    args.output.mkdir(parents=True, exist_ok=False)
    students = {}
    for name, folder in (("student1_epoch189", "pendulum-bc-rlft-student-v1"),
                         ("student2_epoch6", "pendulum-bc-rlft-student-epoch6-v1")):
        root = args.runs / folder
        prior = json.loads((root / "result.json").read_text(encoding="utf-8"))
        source = root / "bc_mean.pt"
        assert prior["development_seeds"] == seeds
        assert sha(source) == prior["checkpoint_sha256"]
        if name == "student2_epoch6":
            assert prior["epoch"] == 6 and prior["selection"] == "fixed_epoch"
            expected = prior["history"][-1]["development"]["returns"]
        else:
            assert prior["best"]["epoch"] == 189 and prior["passed"]
            expected = prior["student_returns"]
        students[name] = check_handoff(source, args.output / f"{name}_ppo_actor.pt",
                                       obs, seeds, noise_seeds, expected)
    result = dict(passed=True, update_count=0, initial_latent_std=0.3,
                  eval_seeds=seeds, noise_seeds=noise_seeds, students=students)
    (args.output / "handoff.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, r in students.items():
        print(name, json.dumps({k: v for k, v in r.items() if not k.endswith("_returns")}))


if __name__ == "__main__":
    main()

