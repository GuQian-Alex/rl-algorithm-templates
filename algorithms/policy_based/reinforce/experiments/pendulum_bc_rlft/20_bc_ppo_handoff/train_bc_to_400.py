"""Train a separate BC student and stop at the first stable -400 pass."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss

from train_bc import evaluate, mean_network, read_split, student_action

THRESHOLD = -400
REQUIRED = 27
CONFIRM_SEEDS = list(range(34000, 34030))


def stats(returns):
    return dict(mean=float(returns.mean()), above_threshold=int((returns > THRESHOLD).sum()),
                worst=float(returns.min()), returns=returns.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixed-epochs", type=int, choices=range(1, 201), metavar="N",
                        help="Save at the selected epoch instead of using the early-stop gate.")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    torch.set_num_threads(1)
    torch.manual_seed(0)  # Same starting seed as the first student; train from scratch.
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    for name, sha in manifest["sha256"].items():
        assert hashlib.sha256((args.data / name).read_bytes()).hexdigest() == sha
    obs, action, train_seeds = read_split(args.data / "train.npz")
    val_obs, val_action, val_seeds = read_split(args.data / "validation.npz")
    dev_seeds = manifest["dev_reset_seeds"]
    groups = [train_seeds, val_seeds, set(dev_seeds), set(CONFIRM_SEEDS),
              set(manifest["reserved_final_eval_seeds"])]
    assert sum(map(len, groups)) == len(set.union(*groups))

    model = mean_network()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    passed = False
    limit = args.fixed_epochs or 200
    for epoch in range(limit + 1):
        if epoch:
            model.train()
            for ids in torch.randperm(len(obs)).split(256):
                loss = mse_loss(student_action(model, obs[ids]), action[ids])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        dev = stats(evaluate(lambda x: student_action(model, x), dev_seeds))
        row = dict(epoch=epoch, development=dev)
        history.append(row)
        print(f"Epoch {epoch}: mean {dev['mean']:.2f}, {dev['above_threshold']}/30 above -400",
              flush=True)
        if args.fixed_epochs is not None:
            if epoch == limit:
                row["confirmation"] = stats(evaluate(lambda x: student_action(model, x), CONFIRM_SEEDS))
            continue
        if dev["mean"] <= THRESHOLD or dev["above_threshold"] < REQUIRED:
            continue
        confirm = stats(evaluate(lambda x: student_action(model, x), CONFIRM_SEEDS))
        row["confirmation"] = confirm
        if confirm["mean"] > THRESHOLD and confirm["above_threshold"] >= REQUIRED:
            passed = True
            break

    args.output.mkdir(parents=True)
    checkpoint_sha = None
    if passed or args.fixed_epochs is not None:
        path = args.output / "bc_mean.pt"
        torch.save(model.state_dict(), path)
        checkpoint_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        restored = mean_network().eval()
        restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        for seeds, key in ((dev_seeds, "development"), (CONFIRM_SEEDS, "confirmation")):
            assert np.array_equal(evaluate(lambda x: student_action(restored, x), seeds),
                                  row[key]["returns"])
    with torch.inference_mode():
        validation_mse = mse_loss(student_action(model, val_obs), val_action).item()
    result = dict(passed=passed, epoch=epoch, threshold=THRESHOLD, required=REQUIRED,
                  selection="fixed_epoch" if args.fixed_epochs is not None else "early_stop",
                  development_seeds=dev_seeds, confirmation_seeds=CONFIRM_SEEDS,
                  validation_mse=validation_mse, history=history, checkpoint_sha256=checkpoint_sha)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in {**row, "passed": passed,
          "validation_mse": validation_mse, "checkpoint_sha256": checkpoint_sha}.items()}, indent=2))


if __name__ == "__main__":
    main()

