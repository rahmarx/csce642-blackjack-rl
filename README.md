# Reinforcement Learning for Blackjack with Increasing State Complexity

CSCE 642 course project.

**Team**
- Kalin Swartz
- Raissa Marques Da Silva

## Overview

We study Blackjack as a sequential decision-making problem, starting from the
classic tabular formulation (player hand value, dealer's visible card, usable
ace) and progressively increasing state complexity (e.g., deck composition)
to investigate when deep RL (DQN) becomes necessary over tabular Q-learning.

## Project plan

See the project proposal (submitted separately via Canvas) for full details on
state/action/transition/reward definitions, baseline, and stretch goals.

## Setup

Requires Python 3.11+.

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## Running

Train the tabular Q-learning baseline:

```bash
python -m blackjack_rl.train --agent q_learning --episodes 500000
```

Train the DQN agent:

```bash
python -m blackjack_rl.train --agent dqn --episodes 100000
```

Both commands periodically evaluate the greedy policy (average return, win
rate, and agreement with reference basic strategy) and save a learning-curve
plot plus the raw metrics as JSON to `results/`. See `--help` for options
(episode count, evaluation frequency, seed).

## Repository structure

```
src/blackjack_rl/
    basic_strategy.py   # reference hit/stand policy, used for evaluation only
    evaluate.py          # average-return and basic-strategy-agreement metrics
    train.py              # training loop + CLI entry point
    agents/
        q_learning.py    # tabular Q-learning (baseline)
        dqn.py           # from-scratch DQN (replay buffer, target network)
results/                 # learning curves and metrics (git-ignored except .gitkeep)
```

## Attribution

- Environment: [gymnasium](https://gymnasium.farama.org/)'s `Blackjack-v1`,
  run with `sab=True` to match the exact rules (infinite deck, dealer sticks
  on all 17s, no blackjack bonus) used in Sutton & Barto, *Reinforcement
  Learning: An Introduction*, 2nd ed., Chapter 5.
- The base tabular Q-learning formulation (player sum, dealer card, usable
  ace) replicates that classic example and is used here strictly as our
  baseline; see the project proposal for what is novel to this project (the
  deck-composition state extension and the tabular-vs-DQN comparison).
- DQN architecture/training loop follows the standard recipe from Mnih et
  al., *Human-level control through deep reinforcement learning*, Nature,
  2015 — implemented from scratch here rather than via an existing RL
  library.
- `basic_strategy.py` encodes the standard no-double/no-split Blackjack
  basic strategy (e.g., Thorp, *Beat the Dealer*, 1966), used only as an
  evaluation reference, not as training signal.
