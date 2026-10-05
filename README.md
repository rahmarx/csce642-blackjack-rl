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

Two environments are available via `--env`:

- `infinite` (default) — gymnasium's `Blackjack-v1`, the classic Sutton &
  Barto formulation. State: `(player_sum, dealer_card, usable_ace)`.
- `finite_deck` — our own single-deck environment that deals without
  replacement and adds the remaining deck composition to the state (the
  Phase 2 "increasing state complexity" extension from the proposal).

```bash
# Phase 1 baseline (simple state)
python -m blackjack_rl.train --agent q_learning --episodes 500000
python -m blackjack_rl.train --agent dqn --episodes 100000

# Phase 2 (state + deck composition)
python -m blackjack_rl.train --agent q_learning --env finite_deck --episodes 500000
python -m blackjack_rl.train --agent dqn --env finite_deck --episodes 100000
```

Each command periodically evaluates the greedy policy (average return, win
rate, and on-policy agreement with reference basic strategy) and saves a
learning-curve plot plus the raw metrics as JSON to `results/`. See
`--help` for options (episode count, evaluation frequency, seed).

To reproduce the full multi-seed experiments and comparison plots:

```bash
python scripts/run_experiments.py --agent q_learning --episodes 500000 --seeds 0 1 2
python scripts/run_experiments.py --agent dqn --episodes 100000 --seeds 0 1 2
python scripts/run_experiments.py --agent q_learning --env finite_deck --episodes 500000 --seeds 0 1 2
python scripts/run_experiments.py --agent dqn --env finite_deck --episodes 100000 --seeds 0 1 2

python scripts/compare_agents.py --runs q_learning dqn q_learning_finite_deck dqn_finite_deck \
    --out crossover_comparison.png --title "Effect of adding deck composition to the state"
```

## Results so far

See `results/crossover_comparison.png` (mean ± std over 3 seeds each; left:
average return, right: on-policy agreement with reference basic strategy):

| Run | avg_return | basic_strategy_agreement |
|---|---|---|
| `q_learning` (simple state) | -0.066 ± 0.014 | 0.899 ± 0.023 |
| `dqn` (simple state) | -0.059 ± 0.011 | 0.924 ± 0.032 |
| `q_learning_finite_deck` (+ deck composition) | -0.166 ± 0.011 | 0.511 ± 0.013 |
| `dqn_finite_deck` (+ deck composition) | -0.065 ± 0.024 | 0.836 ± 0.008 |

On the simple state, tabular Q-learning and DQN perform comparably — the
state space is small enough that a lookup table is no worse than function
approximation. Once deck composition is added, tabular Q-learning's
performance collapses (the extended state space is far too large and sparse
for a table to generalize across; most states are visited only once or
twice even after 500k episodes), while DQN keeps most of its performance
(reaching comparable agreement in a fifth as many episodes). This is the
crossover the proposal's main question asked about: the threshold where
deep RL's function approximation becomes necessary sits somewhere between
these two state representations.

Open question for the literature survey / final report: is DQN's edge here
really about *generalizing* across similar deck compositions, or mostly
about training stability (replay buffer, target network) versus the
tabular agent's noisier per-state updates? Worth separating those two
effects (e.g., a tabular agent with a coarser, hand-crafted discretization
of deck counts) before claiming the result is purely about function
approximation.

## Repository structure

```
src/blackjack_rl/
    basic_strategy.py   # reference hit/stand policy, used for evaluation only
    evaluate.py          # average-return and basic-strategy-agreement metrics
    train.py              # training loop + CLI entry point
    agents/
        q_learning.py    # tabular Q-learning (baseline)
        dqn.py           # from-scratch DQN (replay buffer, target network)
    envs/
        finite_deck_blackjack.py  # Phase 2: single-deck env with deck-composition state
scripts/
    run_experiments.py  # multi-seed training + aggregate mean/std
    compare_agents.py   # learning-curve comparison plots across runs
results/                 # learning curves, metrics (JSON), and plots (PNG)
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
- `envs/finite_deck_blackjack.py` (the Phase 2 state-complexity extension)
  is our own original environment, not part of gymnasium; dealer/reward
  rules match the `infinite` baseline above, but cards are dealt from a
  real single 52-card shoe without replacement.
