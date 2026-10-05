"""Run one agent across multiple seeds and save per-seed + aggregate results.

Usage:
    python scripts/run_experiments.py --agent q_learning --episodes 500000 \
        --seeds 0 1 2 --eval-every 10000 --eval-episodes 20000
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from blackjack_rl.train import (
    RESULTS_DIR,
    _run_name,
    plot_learning_curve,
    save_results,
    train,
)


def aggregate(all_curves: list[list[dict]]) -> list[dict]:
    """all_curves: one learning curve (list of per-checkpoint dicts) per seed,
    all with matching checkpoint episodes. Returns mean/std at each checkpoint."""
    aggregated = []
    for i in range(len(all_curves[0])):
        row = {"episode": all_curves[0][i]["episode"]}
        for key in ("avg_return", "win_rate", "basic_strategy_agreement"):
            values = np.array([curve[i][key] for curve in all_curves])
            row[f"{key}_mean"] = float(values.mean())
            row[f"{key}_std"] = float(values.std())
        aggregated.append(row)
    return aggregated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=["q_learning", "dqn"], required=True)
    parser.add_argument(
        "--env", choices=["infinite", "finite_deck"], default="infinite"
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=20_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--compact-counts", action="store_true")
    parser.add_argument("--double-dqn", action="store_true")
    parser.add_argument(
        "--actions", choices=["hit_stand", "hit_stand_double"], default="hit_stand"
    )
    args = parser.parse_args()
    n_actions = 3 if args.actions == "hit_stand_double" else 2

    run_name = _run_name(
        args.agent, args.env, args.compact_counts, args.double_dqn, n_actions
    )

    all_curves = []
    for seed in args.seeds:
        print(f"=== {run_name} seed={seed} ===")
        _, learning_curve, _ = train(
            agent_type=args.agent,
            n_episodes=args.episodes,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            seed=seed,
            env_id=args.env,
            compact_counts=args.compact_counts,
            n_actions=n_actions,
            double_dqn=args.double_dqn,
        )
        save_results(
            args.agent, learning_curve, seed, args.env, args.compact_counts,
            args.double_dqn, n_actions,
        )
        plot_learning_curve(
            args.agent, learning_curve, seed, args.env, args.compact_counts,
            args.double_dqn, n_actions,
        )
        all_curves.append(learning_curve)

    aggregated = aggregate(all_curves)
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{run_name}_aggregate.json"
    with open(out_path, "w") as f:
        json.dump(
            {"agent": args.agent, "env": args.env, "seeds": args.seeds, "curve": aggregated},
            f,
            indent=2,
        )
    print(f"\nSaved aggregate results to {out_path}")

    final = aggregated[-1]
    print(
        f"\nFinal ({run_name}, {len(args.seeds)} seeds): "
        f"avg_return={final['avg_return_mean']:+.4f} +/- {final['avg_return_std']:.4f}, "
        f"win_rate={final['win_rate_mean']:.3f} +/- {final['win_rate_std']:.3f}, "
        f"basic_strategy_agreement={final['basic_strategy_agreement_mean']:.3f} "
        f"+/- {final['basic_strategy_agreement_std']:.3f}"
    )


if __name__ == "__main__":
    main()
