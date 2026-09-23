"""Reference "basic strategy" policy for Blackjack, restricted to hit/stand.

Standard basic-strategy charts (e.g. Thorp, "Beat the Dealer", 1966) also
recommend doubling down and splitting in some states; since our action space
is hit/stand only, those states are mapped to the action a real player would
take if doubling/splitting were unavailable (almost always "hit"). This is
used only as an evaluation reference (how often does a learned policy agree
with basic strategy), not as training signal.

STAND = 0, HIT = 1, matching gymnasium's Blackjack-v1 action encoding.
"""

STAND = 0
HIT = 1


def basic_strategy_action(player_sum: int, dealer_card: int, usable_ace: bool) -> int:
    """dealer_card is 1-10, where 1 represents an Ace (gymnasium's encoding)."""
    if usable_ace:
        if player_sum >= 19:
            return STAND
        if player_sum == 18:
            return STAND if dealer_card in (2, 7, 8) else HIT
        return HIT  # soft 13-17

    if player_sum >= 17:
        return STAND
    if 13 <= player_sum <= 16:
        return STAND if 2 <= dealer_card <= 6 else HIT
    if player_sum == 12:
        return STAND if 4 <= dealer_card <= 6 else HIT
    return HIT  # player_sum <= 11
