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

# Ablation: does a compact deck-composition feature rescue tabular Q-learning?
python scripts/run_experiments.py --agent q_learning --env finite_deck --compact-counts \
    --episodes 500000 --seeds 0 1 2

python scripts/compare_agents.py \
    --runs q_learning dqn q_learning_finite_deck dqn_finite_deck q_learning_finite_deck_compact \
    --out crossover_comparison.png --title "Effect of adding deck composition to the state"
```

## Results so far

See `results/crossover_comparison.png` (mean ± std over 3 seeds each; left:
average return, right: on-policy agreement with reference basic strategy):

| Run | avg_return | basic_strategy_agreement |
|---|---|---|
| `q_learning` (simple state) | -0.066 ± 0.014 | 0.899 ± 0.023 |
| `dqn` (simple state) | -0.059 ± 0.011 | 0.924 ± 0.032 |
| `q_learning_finite_deck` (+ 10-dim deck counts) | -0.166 ± 0.011 | 0.511 ± 0.013 |
| `dqn_finite_deck` (+ 10-dim deck counts) | -0.065 ± 0.024 | 0.836 ± 0.008 |
| `q_learning_finite_deck_compact` (+ Hi-Lo running count) | -0.055 ± 0.013 | 0.864 ± 0.012 |

On the simple state, tabular Q-learning and DQN perform comparably. Adding
the full 10-dimensional deck-composition feature collapses tabular
Q-learning's performance (that state space is far too large and sparse for
a lookup table to generalize across; most states are visited only once or
twice even after 500k episodes), while DQN keeps most of its performance.

That by itself would suggest deep RL's function approximation is what's
"necessary" once state complexity grows — but a follow-up ablation
complicates that story. Collapsing the 10-dim deck-count feature down to a
single integer (the classic Hi-Lo card-counting running count; see
Attribution) and handing *that* to the same tabular Q-learning agent
(`q_learning_finite_deck_compact`) recovers essentially all of the lost
performance — matching or slightly beating DQN on both metrics, without any
function approximation at all.

So the honest conclusion is narrower than "DQN is necessary here": the
original tabular agent wasn't failing because tabular methods are
fundamentally inadequate for this problem, but because the *raw* state
representation (10 independent per-rank counts) was too high-dimensional
and sparse for a lookup table, regardless of algorithm. DQN's function
approximation is one way to cope with that; a hand-crafted low-dimensional
feature (informed by domain knowledge -- what real card counters already
use) is another, and cheaper, way to get there. This reframes the project's
main question: rather than "when does deep RL become necessary," the more
precise question this result supports is "when does the *raw* state
representation outrun what a tabular method can handle, and can feature
engineering substitute for function approximation?" Worth leading with this
framing in the literature survey and final report, citing the bias-variance
tradeoff between hand-designed features and learned representations.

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
- The compact-counts ablation's running-count feature is the Hi-Lo
  card-counting system (Dubner, 1963; see Thorp, *Beat the Dealer*, rev.
  ed.) — a well-known technique from the card-counting literature, used
  here only as a feature for the RL agent, not as a claim of originality
  for the counting system itself.
