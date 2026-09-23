"""Tabular Q-learning agent for Blackjack (baseline algorithm)."""

from collections import defaultdict

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_episodes: int = 200_000,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_episodes = epsilon_decay_episodes
        self.q_table: dict[tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(n_actions)
        )

    def epsilon(self, episode: int) -> float:
        frac = min(episode / self.epsilon_decay_episodes, 1.0)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def select_action(self, state: tuple, episode: int, greedy: bool = False) -> int:
        if not greedy and np.random.rand() < self.epsilon(episode):
            return np.random.randint(self.n_actions)
        q_values = self.q_table[state]
        return int(np.argmax(q_values))

    def update(
        self,
        state: tuple,
        action: int,
        reward: float,
        next_state: tuple,
        done: bool,
    ) -> None:
        target = reward
        if not done:
            target += self.gamma * np.max(self.q_table[next_state])
        td_error = target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error
