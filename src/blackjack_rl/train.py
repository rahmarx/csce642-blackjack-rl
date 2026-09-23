"""Train and evaluate tabular Q-learning or DQN on gymnasium's Blackjack-v1.

Environment follows Sutton & Barto's exact rules (sab=True, natural=False):
infinite deck (cards drawn with replacement), dealer sticks on all 17s,
reward +1/0/-1 with no blackjack bonus. This is the classic formulation used
as our baseline (see project proposal / README for the attribution note).

Usage:
    python -m blackjack_rl.train --agent q_learning --episodes 500000
    python -m blackjack_rl.train --agent dqn --episodes 100000
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from blackjack_rl.agents.dqn import DQNAgent
from blackjack_rl.agents.q_learning import QLearningAgent
from blackjack_rl.evaluate import basic_strategy_agreement, evaluate_policy

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def encode_state(state: tuple) -> np.ndarray:
    player_sum, dealer_card, usable_ace = state
    return np.array(
        [player_sum / 21.0, dealer_card / 10.0, float(usable_ace)], dtype=np.float32
    )


def make_agent(agent_type: str, epsilon_decay_episodes: int):
    if agent_type == "q_learning":
        return QLearningAgent(
            n_actions=2, epsilon_decay_episodes=epsilon_decay_episodes
        )
    if agent_type == "dqn":
        return DQNAgent(
            state_dim=3, n_actions=2, epsilon_decay_episodes=epsilon_decay_episodes
        )
    raise ValueError(f"Unknown agent type: {agent_type}")


def greedy_action_fn(agent, agent_type: str):
    if agent_type == "q_learning":
        return lambda state: agent.select_action(state, episode=0, greedy=True)
    return lambda state: agent.select_action(
        encode_state(state), episode=0, greedy=True
    )


def train(
    agent_type: str,
    n_episodes: int,
    eval_every: int,
    eval_episodes: int,
    seed: int,
):
    train_env = gym.make("Blackjack-v1", natural=False, sab=True)
    eval_env = gym.make("Blackjack-v1", natural=False, sab=True)
    train_env.reset(seed=seed)
    eval_env.reset(seed=seed + 1)
    np.random.seed(seed)

    epsilon_decay_episodes = max(int(n_episodes * 0.5), 1)
    agent = make_agent(agent_type, epsilon_decay_episodes)

    learning_curve = []  # (episode, avg_return, win_rate, basic_strategy_agreement)
    episode_returns = []

    start = time.time()
    for episode in range(1, n_episodes + 1):
        state, _ = train_env.reset()
        done = False
        episode_return = 0.0

        while not done:
            if agent_type == "q_learning":
                action = agent.select_action(state, episode)
            else:
                action = agent.select_action(encode_state(state), episode)

            next_state, reward, terminated, truncated, _ = train_env.step(action)
            done = terminated or truncated

            if agent_type == "q_learning":
                agent.update(state, action, reward, next_state, done)
            else:
                agent.remember(
                    encode_state(state),
                    action,
                    reward,
                    encode_state(next_state),
                    float(done),
                )
                agent.train_step()

            state = next_state
            episode_return += reward

        episode_returns.append(episode_return)

        if episode % eval_every == 0:
            action_fn = greedy_action_fn(agent, agent_type)
            eval_metrics = evaluate_policy(eval_env, action_fn, eval_episodes)
            agreement = basic_strategy_agreement(action_fn)
            learning_curve.append(
                {
                    "episode": episode,
                    "avg_return": eval_metrics["avg_return"],
                    "win_rate": eval_metrics["win_rate"],
                    "basic_strategy_agreement": agreement,
                }
            )
            elapsed = time.time() - start
            print(
                f"[{agent_type}] episode {episode:>8} | "
                f"avg_return={eval_metrics['avg_return']:+.4f} | "
                f"win_rate={eval_metrics['win_rate']:.3f} | "
                f"basic_strategy_agreement={agreement:.3f} | "
                f"elapsed={elapsed:.1f}s"
            )

    train_env.close()
    eval_env.close()
    return agent, learning_curve, episode_returns


def save_results(agent_type: str, learning_curve: list[dict], seed: int) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{agent_type}_seed{seed}_learning_curve.json"
    with open(out_path, "w") as f:
        json.dump(learning_curve, f, indent=2)
    return out_path


def plot_learning_curve(agent_type: str, learning_curve: list[dict], seed: int) -> Path:
    import matplotlib.pyplot as plt

    episodes = [row["episode"] for row in learning_curve]
    avg_returns = [row["avg_return"] for row in learning_curve]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(episodes, avg_returns)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Average evaluation return")
    ax.set_title(f"{agent_type} on Blackjack-v1 (seed={seed})")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{agent_type}_seed{seed}_learning_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agent", choices=["q_learning", "dqn"], default="q_learning"
    )
    parser.add_argument("--episodes", type=int, default=500_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    agent, learning_curve, _ = train(
        agent_type=args.agent,
        n_episodes=args.episodes,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
    )

    curve_path = save_results(args.agent, learning_curve, args.seed)
    plot_path = plot_learning_curve(args.agent, learning_curve, args.seed)
    print(f"\nSaved learning curve data to {curve_path}")
    print(f"Saved learning curve plot to {plot_path}")

    final = learning_curve[-1]
    print(
        f"\nFinal ({args.agent}): avg_return={final['avg_return']:+.4f}, "
        f"win_rate={final['win_rate']:.3f}, "
        f"basic_strategy_agreement={final['basic_strategy_agreement']:.3f}"
    )


if __name__ == "__main__":
    main()
