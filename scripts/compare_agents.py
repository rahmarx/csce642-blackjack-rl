"""Plot learning curves (mean +/- std across seeds) for a set of runs side
by side, using the aggregate JSON files produced by run_experiments.py.

Usage:
    python scripts/compare_agents.py --runs q_learning dqn \
        --out q_learning_vs_dqn.png --title "Tabular Q-learning vs. DQN"

    python scripts/compare_agents.py \
        --runs q_learning_finite_deck dqn_finite_deck \
        --out finite_deck_comparison.png \
        --title "Tabular Q-learning vs. DQN with deck composition"
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt

from blackjack_rl.train import RESULTS_DIR

METRICS = [
    ("avg_return", "Average evaluation return"),
    ("basic_strategy_agreement", "Agreement with basic strategy"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", nargs="+", default=["q_learning", "dqn"],
        help="Run names, matching <name>_aggregate.json files in results/.",
    )
    parser.add_argument("--out", default="q_learning_vs_dqn.png")
    parser.add_argument(
        "--title", default="Tabular Q-learning vs. DQN on Blackjack-v1"
    )
    args = parser.parse_args()

    curves = {}
    for run in args.runs:
        path = RESULTS_DIR / f"{run}_aggregate.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — run scripts/run_experiments.py for '{run}' first."
            )
        with open(path) as f:
            curves[run] = json.load(f)["curve"]

    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5))
    for ax, (metric, ylabel) in zip(axes, METRICS):
        for run in args.runs:
            curve = curves[run]
            episodes = [row["episode"] for row in curve]
            mean = [row[f"{metric}_mean"] for row in curve]
            std = [row[f"{metric}_std"] for row in curve]
            lower = [m - s for m, s in zip(mean, std)]
            upper = [m + s for m, s in zip(mean, std)]
            ax.plot(episodes, mean, label=run)
            ax.fill_between(episodes, lower, upper, alpha=0.2)
        ax.set_xlabel("Training episode")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(f"{args.title} (mean ± std over seeds)")
    fig.tight_layout()

    out_path = RESULTS_DIR / args.out
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot to {out_path}")


if __name__ == "__main__":
    main()
