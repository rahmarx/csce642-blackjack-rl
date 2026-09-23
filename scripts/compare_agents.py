"""Plot Q-learning vs. DQN learning curves (mean +/- std across seeds) side
by side, using the aggregate JSON files produced by run_experiments.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt

from blackjack_rl.train import RESULTS_DIR

AGENTS = ["q_learning", "dqn"]
METRICS = [
    ("avg_return", "Average evaluation return"),
    ("basic_strategy_agreement", "Agreement with basic strategy"),
]


def main():
    curves = {}
    for agent in AGENTS:
        path = RESULTS_DIR / f"{agent}_aggregate.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — run scripts/run_experiments.py for '{agent}' first."
            )
        with open(path) as f:
            curves[agent] = json.load(f)["curve"]

    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5))
    for ax, (metric, ylabel) in zip(axes, METRICS):
        for agent in AGENTS:
            curve = curves[agent]
            episodes = [row["episode"] for row in curve]
            mean = [row[f"{metric}_mean"] for row in curve]
            std = [row[f"{metric}_std"] for row in curve]
            lower = [m - s for m, s in zip(mean, std)]
            upper = [m + s for m, s in zip(mean, std)]
            ax.plot(episodes, mean, label=agent)
            ax.fill_between(episodes, lower, upper, alpha=0.2)
        ax.set_xlabel("Training episode")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle("Tabular Q-learning vs. DQN on Blackjack-v1 (mean ± std over seeds)")
    fig.tight_layout()

    out_path = RESULTS_DIR / "q_learning_vs_dqn.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot to {out_path}")


if __name__ == "__main__":
    main()
