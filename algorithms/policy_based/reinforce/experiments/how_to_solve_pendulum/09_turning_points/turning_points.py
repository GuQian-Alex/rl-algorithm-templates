"""Summarize the 10M Pendulum run near the two return-curve turns."""
import argparse
import csv
from pathlib import Path
from statistics import mean

METRICS = ("approx_kl", "grad_norm", "action_std", "action_clip_rate", "mu_clip_rate")
ENDS = (*range(1_600_000, 3_600_001, 200_000), 5_000_000)


def summarize(run):
    for seed in range(3):
        with (run / f"value_seed{seed}.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        for end in ENDS:
            start = end - 200_000
            window = [row for row in rows if start < int(row["env_steps"]) <= end]
            assert len(window) == 100 and int(window[-1]["env_steps"]) == end
            yield {
                "seed": seed,
                "window_start_exclusive": start,
                "window_end_inclusive": end,
                "eval_return_at_window_end": float(window[-1]["eval_return_mean"]),
                **{key: mean(float(row[key]) for row in window) for key in METRICS},
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing value_seed0/1/2.csv")
    parser.add_argument("output", type=Path, help="Output CSV")
    args = parser.parse_args()
    rows = list(summarize(args.run))
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
