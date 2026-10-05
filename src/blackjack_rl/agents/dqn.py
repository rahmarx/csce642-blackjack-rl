"""Deep Q-Network agent for Blackjack, implemented from scratch with PyTorch.

Architecture and training loop (replay buffer, target network, epsilon-greedy
exploration) follow the standard DQN recipe (Mnih et al., 2015); this is our
own implementation rather than a call into an existing RL library.

Optionally uses the Double DQN target (van Hasselt et al., 2016): the
policy network picks the next action (argmax), and the target network only
evaluates it, decoupling action selection from action evaluation to reduce
the overestimation bias of vanilla DQN's max over the target network.
"""

import random
from collections import deque

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        alpha: float = 1e-3,
        gamma: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_episodes: int = 50_000,
        buffer_capacity: int = 50_000,
        batch_size: int = 64,
        target_update_every: int = 500,
        device: str = "cpu",
        double_dqn: bool = False,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.double_dqn = double_dqn
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_episodes = epsilon_decay_episodes
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.device = torch.device(device)

        self.policy_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=alpha)
        self.buffer = ReplayBuffer(buffer_capacity)
        self._train_steps = 0

    def epsilon(self, episode: int) -> float:
        frac = min(episode / self.epsilon_decay_episodes, 1.0)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def select_action(self, state, episode: int, greedy: bool = False) -> int:
        if not greedy and np.random.rand() < self.epsilon(episode):
            return np.random.randint(self.n_actions)
        with torch.no_grad():
            state_t = torch.as_tensor(
                np.array(state, dtype=np.float32), device=self.device
            ).unsqueeze(0)
            q_values = self.policy_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def remember(self, state, action, reward, next_state, done) -> None:
        self.buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> None:
        if len(self.buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size
        )
        states_t = torch.as_tensor(states, device=self.device)
        actions_t = torch.as_tensor(actions, device=self.device)
        rewards_t = torch.as_tensor(rewards, device=self.device)
        next_states_t = torch.as_tensor(next_states, device=self.device)
        dones_t = torch.as_tensor(dones, device=self.device)

        q_values = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
                next_q_values = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
            else:
                next_q_values = self.target_net(next_states_t).max(dim=1)[0]
            targets = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        loss = nn.functional.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._train_steps += 1
        if self._train_steps % self.target_update_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
