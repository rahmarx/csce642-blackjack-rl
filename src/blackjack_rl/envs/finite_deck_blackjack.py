"""Single-deck Blackjack with an observable deck-composition feature.

gymnasium's built-in `Blackjack-v1` draws cards *with* replacement from an
infinite deck (by design, per Sutton & Barto, Ch. 5 -- this keeps the state
Markov in just (player_sum, dealer_card, usable_ace), but means there is no
such thing as "deck composition" to track). To study the Phase 2 question
from the proposal (does adding deck composition as a state feature make
DQN's function approximation necessary?), this environment instead deals
from a real single 52-card shoe, without replacement, reshuffling whenever
too few cards remain to safely deal a hand.

Per the project proposal's stated assumption: all previously played cards,
including the dealer's hole card, are treated as visible once dealt, so the
remaining deck composition is fully and deterministically observable (not a
realistic rule -- real Blackjack hides the hole card until the dealer's
turn -- but an explicit simplification to keep this a fully observed MDP
rather than a POMDP).

Rules match our gymnasium baseline: dealer sticks on all 17s (soft or
hard), no natural-blackjack bonus payout, reward +1/0/-1.

Observation: (player_sum, dealer_card, usable_ace, *remaining_counts)
where remaining_counts is a 10-tuple, remaining_counts[r-1] = number of
rank-r cards left in the shoe (r=1..10; rank 10 represents 10/J/Q/K).

Action space defaults to {STAND, HIT}; callers that want the "doubling
down" stretch goal pass DOUBLE as a third action (see blackjack_rl.train's
--actions flag). DOUBLE is only legal as the very first decision (exactly 2
cards in hand): the player draws exactly one more card, is forced to stand,
and the payout is doubled (+-2 instead of +-1). A DOUBLE chosen after the
player has already hit is not a legal move in real Blackjack; rather than
erroring (which would require explicit action masking during epsilon-greedy
exploration), it is silently treated as a HIT.
"""

import random

RANKS = list(range(1, 11))  # 1 = Ace, 10 = any of 10/J/Q/K
# A single 52-card deck: four of each rank 1-9, sixteen of rank 10 (4 suits x
# {10, J, Q, K}).
FULL_DECK_COUNTS = tuple([4] * 9 + [16])
RESHUFFLE_THRESHOLD = 15  # reshuffle before a hand if fewer cards remain

STAND, HIT, DOUBLE = 0, 1, 2

# Hi-Lo card-counting system (Dubner, 1963; see Thorp, "Beat the Dealer",
# rev. ed.): low cards (2-6) count +1 when removed from the shoe, neutral
# cards (7-9) count 0, high cards (10/J/Q/K/A) count -1. The running count
# is a single integer summary of deck composition -- in contrast to the
# full 10-dimensional remaining_counts vector, this is the kind of compact
# feature a human card counter (and a tabular Q-learning agent) can actually
# condition on without the state space exploding.
HI_LO_VALUES = (-1, 1, 1, 1, 1, 1, 0, 0, 0, -1)  # index r-1, for rank r=1..10


def running_count(remaining_counts) -> int:
    removed = [FULL_DECK_COUNTS[i] - remaining_counts[i] for i in range(10)]
    return sum(value * n for value, n in zip(HI_LO_VALUES, removed))


def hand_value(cards: list[int]) -> tuple[int, bool]:
    total = sum(cards)
    usable_ace = 1 in cards and total + 10 <= 21
    if usable_ace:
        total += 10
    return total, usable_ace


class FiniteDeckBlackjackEnv:
    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)
        self.shoe: list[int] = []
        self.counts: list[int] = list(FULL_DECK_COUNTS)
        self.player_hand: list[int] = []
        self.dealer_hand: list[int] = []
        self._shuffle()

    def _shuffle(self) -> None:
        self.shoe = [rank for rank in RANKS for _ in range(FULL_DECK_COUNTS[rank - 1])]
        self._rng.shuffle(self.shoe)
        self.counts = list(FULL_DECK_COUNTS)

    def _draw(self) -> int:
        card = self.shoe.pop()
        self.counts[card - 1] -= 1
        return card

    def _obs(self) -> tuple:
        player_sum, usable_ace = hand_value(self.player_hand)
        dealer_card = self.dealer_hand[0]
        return (player_sum, dealer_card, usable_ace, *self.counts)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._rng.seed(seed)
        if len(self.shoe) < RESHUFFLE_THRESHOLD:
            self._shuffle()

        self.player_hand = [self._draw(), self._draw()]
        self.dealer_hand = [self._draw(), self._draw()]
        return self._obs(), {}

    def step(self, action: int):
        if action == DOUBLE and len(self.player_hand) != 2:
            action = HIT  # illegal double (already hit) silently falls back to hit

        if action == HIT:
            self.player_hand.append(self._draw())
            player_sum, _ = hand_value(self.player_hand)
            if player_sum > 21:
                return self._obs(), -1.0, True, False, {}
            return self._obs(), 0.0, False, False, {}

        if action == DOUBLE:
            self.player_hand.append(self._draw())
            player_sum, _ = hand_value(self.player_hand)
            if player_sum > 21:
                return self._obs(), -2.0, True, False, {}
            return self._resolve(stake=2.0)

        return self._resolve(stake=1.0)  # STAND

    def _resolve(self, stake: float):
        """Play out the dealer's hand in full and settle at the given stake
        (1.0 for a stand, 2.0 after a double-down)."""
        dealer_sum, _ = hand_value(self.dealer_hand)
        while dealer_sum < 17:
            self.dealer_hand.append(self._draw())
            dealer_sum, _ = hand_value(self.dealer_hand)

        player_sum, _ = hand_value(self.player_hand)
        if dealer_sum > 21 or player_sum > dealer_sum:
            reward = stake
        elif player_sum < dealer_sum:
            reward = -stake
        else:
            reward = 0.0
        return self._obs(), reward, True, False, {}

    def close(self) -> None:
        pass
