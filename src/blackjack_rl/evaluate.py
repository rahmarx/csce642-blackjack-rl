"""Evaluation utilities: average return, win rate, and on-policy agreement
with reference basic strategy (fraction of real decisions, sampled from
states the policy actually visits in env, that match basic strategy).

Agreement is measured on-policy rather than by enumerating the full
(player_sum, dealer_card, usable_ace) grid for two reasons: (1) it weights
states by how often they actually occur, not uniformly; and (2) it is the
only sound option for the finite_deck environment, whose state includes
remaining deck counts -- a tabular agent's Q-table has no entry at all for
a synthetic/unvisited deck-count combination, so evaluating off-policy there
would just measure default tie-breaking, not learning.
"""

from collections.abc import Callable

import numpy as np

from blackjack_rl.basic_strategy import basic_strategy_action


def evaluate_policy(
    env,
    select_greedy_action: Callable[[tuple], int],
    n_episodes: int = 10_000,
) -> dict:
    returns = []
    bs_total = 0
    bs_matches = 0
    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        episode_return = 0.0
        while not done:
            action = select_greedy_action(state)
            reference_action = basic_strategy_action(
                state[0], state[1], bool(state[2])
            )
            bs_total += 1
            bs_matches += int(action == reference_action)

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_return += reward
        returns.append(episode_return)

    returns = np.array(returns)
    return {
        "avg_return": float(returns.mean()),
        "win_rate": float((returns > 0).mean()),
        "draw_rate": float((returns == 0).mean()),
        "loss_rate": float((returns < 0).mean()),
        "basic_strategy_agreement": bs_matches / bs_total,
    }
