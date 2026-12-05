"""Clone the teacher's torque labels, then test the student in the simulator."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn.functional import mse_loss


def mean_network():
    return nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, 1))


def student_action(model, obs):
    return 2 * torch.tanh(model(obs))


def read_split(path):
    with np.load(path, allow_pickle=False) as data:
        obs = torch.from_numpy(data["observations"].reshape(-1, 3)).float()
        actions = torch.from_numpy(data["actions"].reshape(-1, 1)).float()
        return obs, actions, set(data["reset_seeds"].tolist())


@torch.inference_mode()
def evaluate(act, seeds):
    returns = []
    with gym.make("Pendulum-v1", g=10.0) as env:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            score = 0.0
            for step in range(200):
                action = act(torch.from_numpy(obs)).numpy()
                assert np.isfinite(action).all() and np.abs(action).max() <= 2
                obs, reward, terminated, truncated, _ = env.step(action)
                score += reward
                if terminated or truncated:
                    break
            assert step == 199 and truncated and not terminated
            returns.append(score)
    return np.array(returns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    for name, sha in manifest["sha256"].items():
        assert hashlib.sha256((args.data / name).read_bytes()).hexdigest() == sha
    train_obs, train_actions, train_seeds = read_split(args.data / "train.npz")
    val_obs, val_actions, val_seeds = read_split(args.data / "validation.npz")
    dev_seeds = manifest["dev_reset_seeds"]
    reserved_seeds = manifest["reserved_final_eval_seeds"]
    groups = [train_seeds, val_seeds, set(dev_seeds), set(reserved_seeds)]
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert (len(train_seeds), len(val_seeds), len(dev_seeds)) == (96, 32, 30)

    student = mean_network()
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    history = []
    best_val = float("inf")
    for epoch in range(1, 201):
        for ids in torch.randperm(len(train_obs)).split(256):
            loss = mse_loss(student_action(student, train_obs[ids]), train_actions[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            train_mse = mse_loss(student_action(student, train_obs), train_actions).item()
            val_mse = mse_loss(student_action(student, val_obs), val_actions).item()
        history.append(dict(epoch=epoch, train_mse=train_mse, validation_mse=val_mse))
        if val_mse < best_val:
            best_val = val_mse
            best_epoch, best_weights = epoch, copy.deepcopy(student.state_dict())
        if epoch % 50 == 0:
            print(f"Epoch {epoch}: train MSE={train_mse:.5f}, validation MSE={val_mse:.5f}",
                  flush=True)

    args.output.mkdir(parents=True)
    candidate = args.output / "bc_mean.pt"
    torch.save(best_weights, candidate)
    student.load_state_dict(torch.load(candidate, weights_only=True, map_location="cpu"))
    student.eval()
    teacher = mean_network()
    teacher.load_state_dict(torch.load(args.data / "teacher_mean.pt", weights_only=True,
                                      map_location="cpu"))
    teacher.eval()

    # Use the simulator's next observation, not the next observation from the dataset.
    teacher_returns = evaluate(lambda obs: teacher(obs).clamp(-2, 2), dev_seeds)
    student_returns = evaluate(lambda obs: student_action(student, obs), dev_seeds)
    assert np.allclose(teacher_returns, manifest["teacher_dev"]["returns"], rtol=0, atol=1e-9)
    gap = float(teacher_returns.mean() - student_returns.mean())
    passed = bool(teacher_returns.mean() >= -200 and student_returns.mean() >= -200 and gap <= 25)
    result = dict(
        best=history[best_epoch - 1], history=history, seed=0, batch_size=256, lr=1e-3,
        development_seeds=dev_seeds, teacher_returns=teacher_returns.tolist(),
        student_returns=student_returns.tolist(), teacher_mean=float(teacher_returns.mean()),
        student_mean=float(student_returns.mean()), teacher_minus_student=gap,
        teacher_at_least_minus_200=int((teacher_returns >= -200).sum()),
        student_at_least_minus_200=int((student_returns >= -200).sum()),
        passed=passed, checkpoint_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        dataset_sha256=manifest["sha256"],
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in
                      ("history", "development_seeds", "teacher_returns", "student_returns")},
                     indent=2))


if __name__ == "__main__":
    main()

