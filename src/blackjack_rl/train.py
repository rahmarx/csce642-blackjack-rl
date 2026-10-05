"""Train and evaluate tabular Q-learning or DQN on Blackjack.

Two environments are supported (see --env):

  infinite    gymnasium's Blackjack-v1 with sab=True, natural=False: an
              infinite deck (cards drawn with replacement), dealer sticks on
              all 17s, reward +1/0/-1, no blackjack bonus. This is the
              classic Sutton & Barto formulation, used as our Phase 1
              baseline (see project proposal / README for the attribution
              note). State: (player_sum, dealer_card, usable_ace).

  finite_deck Our own single-deck environment (blackjack_rl.envs) that deals
              without replacement and exposes the remaining deck composition
              as part of the state -- the Phase 2 "increasing state
              complexity" extension from the proposal. Same reward/dealer
              rules as above. State: (player_sum, dealer_card, usable_ace,
              *remaining_counts_per_rank).

Usage:
    python -m blackjack_rl.train --agent q_learning --episodes 500000
    python -m blackjack_rl.train --agent dqn --env finite_deck --episodes 100000
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from blackjack_rl.agents.dqn import DQNAgent
from blackjack_rl.agents.q_learning import QLearningAgent
from blackjack_rl.envs.finite_deck_blackjack import (
    FULL_DECK_COUNTS,
    FiniteDeckBlackjackEnv,
)
from blackjack_rl.evaluate import evaluate_policy

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

STATE_DIM = {"infinite": 3, "finite_deck": 13}

# Per-rank max count (ranks 1-9 have 4 copies each in a single deck, rank 10
# -- standing in for 10/J/Q/K -- has 16), used to normalize deck counts to
# [0, 1] for the DQN's input features.
_MAX_COUNTS = np.array(FULL_DECK_COUNTS, dtype=np.float32)


def make_env(env_id: str, seed: int):
    if env_id == "infinite":
        env = gym.make("Blackjack-v1", natural=False, sab=True)
        env.reset(seed=seed)
        return env
    if env_id == "finite_deck":
        return FiniteDeckBlackjackEnv(seed=seed)
    raise ValueError(f"Unknown env: {env_id}")


def encode_state(env_id: str, state: tuple) -> np.ndarray:
    player_sum, dealer_card, usable_ace = state[0], state[1], state[2]
    base = [player_sum / 21.0, dealer_card / 10.0, float(usable_ace)]
    if env_id == "infinite":
        return np.array(base, dtype=np.float32)
    counts = np.array(state[3:], dtype=np.float32) / _MAX_COUNTS
    return np.array(base + counts.tolist(), dtype=np.float32)


def make_agent(agent_type: str, env_id: str, epsilon_decay_episodes: int):
    if agent_type == "q_learning":
        return QLearningAgent(
            n_actions=2, epsilon_decay_episodes=epsilon_decay_episodes
        )
    if agent_type == "dqn":
        return DQNAgent(
            state_dim=STATE_DIM[env_id],
            n_actions=2,
            epsilon_decay_episodes=epsilon_decay_episodes,
        )
    raise ValueError(f"Unknown agent type: {agent_type}")


def greedy_action_fn(agent, agent_type: str, env_id: str):
    if agent_type == "q_learning":
        return lambda state: agent.select_action(state, episode=0, greedy=True)
    return lambda state: agent.select_action(
        encode_state(env_id, state), episode=0, greedy=True
    )


def train(
    agent_type: str,
    n_episodes: int,
    eval_every: int,
    eval_episodes: int,
    seed: int,
    env_id: str = "infinite",
):
    train_env = make_env(env_id, seed)
    eval_env = make_env(env_id, seed + 1)
    np.random.seed(seed)

    epsilon_decay_episodes = max(int(n_episodes * 0.5), 1)
    agent = make_agent(agent_type, env_id, epsilon_decay_episodes)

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
                action = agent.select_action(encode_state(env_id, state), episode)

            next_state, reward, terminated, truncated, _ = train_env.step(action)
            done = terminated or truncated

            if agent_type == "q_learning":
                agent.update(state, action, reward, next_state, done)
            else:
                agent.remember(
                    encode_state(env_id, state),
                    action,
                    reward,
                    encode_state(env_id, next_state),
                    float(done),
                )
                agent.train_step()

            state = next_state
            episode_return += reward

        episode_returns.append(episode_return)

        if episode % eval_every == 0:
            action_fn = greedy_action_fn(agent, agent_type, env_id)
            eval_metrics = evaluate_policy(eval_env, action_fn, eval_episodes)
            learning_curve.append(
                {
                    "episode": episode,
                    "avg_return": eval_metrics["avg_return"],
                    "win_rate": eval_metrics["win_rate"],
                    "basic_strategy_agreement": eval_metrics["basic_strategy_agreement"],
                }
            )
            elapsed = time.time() - start
            print(
                f"[{agent_type}/{env_id}] episode {episode:>8} | "
                f"avg_return={eval_metrics['avg_return']:+.4f} | "
                f"win_rate={eval_metrics['win_rate']:.3f} | "
                f"basic_strategy_agreement={eval_metrics['basic_strategy_agreement']:.3f} | "
                f"elapsed={elapsed:.1f}s"
            )

    train_env.close()
    eval_env.close()
    return agent, learning_curve, episode_returns


def _run_name(agent_type: str, env_id: str) -> str:
    return agent_type if env_id == "infinite" else f"{agent_type}_{env_id}"


def save_results(agent_type: str, learning_curve: list[dict], seed: int, env_id: str = "infinite") -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{_run_name(agent_type, env_id)}_seed{seed}_learning_curve.json"
    with open(out_path, "w") as f:
        json.dump(learning_curve, f, indent=2)
    return out_path


def plot_learning_curve(agent_type: str, learning_curve: list[dict], seed: int, env_id: str = "infinite") -> Path:
    import matplotlib.pyplot as plt

    episodes = [row["episode"] for row in learning_curve]
    avg_returns = [row["avg_return"] for row in learning_curve]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(episodes, avg_returns)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Average evaluation return")
    ax.set_title(f"{agent_type} on {env_id} Blackjack (seed={seed})")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{_run_name(agent_type, env_id)}_seed{seed}_learning_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agent", choices=["q_learning", "dqn"], default="q_learning"
    )
    parser.add_argument(
        "--env", choices=["infinite", "finite_deck"], default="infinite"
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
        env_id=args.env,
    )

    curve_path = save_results(args.agent, learning_curve, args.seed, args.env)
    plot_path = plot_learning_curve(args.agent, learning_curve, args.seed, args.env)
    print(f"\nSaved learning curve data to {curve_path}")
    print(f"Saved learning curve plot to {plot_path}")

    final = learning_curve[-1]
    print(
        f"\nFinal ({args.agent}/{args.env}): avg_return={final['avg_return']:+.4f}, "
        f"win_rate={final['win_rate']:.3f}, "
        f"basic_strategy_agreement={final['basic_strategy_agreement']:.3f}"
    )


if __name__ == "__main__":
    main()
