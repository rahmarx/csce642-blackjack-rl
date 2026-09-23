"""Evaluation utilities: average return and agreement with basic strategy."""

from collections.abc import Callable

import numpy as np

from blackjack_rl.basic_strategy import basic_strategy_action


def evaluate_policy(
    env,
    select_greedy_action: Callable[[tuple], int],
    n_episodes: int = 10_000,
) -> dict:
    returns = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        episode_return = 0.0
        while not done:
            action = select_greedy_action(state)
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
    }


def basic_strategy_agreement(select_greedy_action: Callable[[tuple], int]) -> float:
    """Fraction of (player_sum, dealer_card, usable_ace) states where the
    given policy agrees with reference basic strategy. Enumerates the full
    reachable state space (player_sum 4-21, dealer_card 1-10, usable_ace)."""
    total = 0
    matches = 0
    for usable_ace in (False, True):
        player_range = range(12, 22) if usable_ace else range(4, 22)
        for player_sum in player_range:
            for dealer_card in range(1, 11):
                state = (player_sum, dealer_card, usable_ace)
                agent_action = select_greedy_action(state)
                reference_action = basic_strategy_action(
                    player_sum, dealer_card, usable_ace
                )
                total += 1
                if agent_action == reference_action:
                    matches += 1
    return matches / total
