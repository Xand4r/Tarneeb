import numpy as np

from tarneeb import cards, game
from tarneeb.game import Observation, Phase

# Turns an Observation into a fixed-size float vector: one token of the round for the network.
# Seats are relative to the observing player: 0 = self, 1 = left opponent (plays next), 2 = partner, 3 = right opponent.
# Only what the Observation shows is encoded. Remembering earlier tokens (card counting) is the network's job:
# curr_trick + last_trick together hold every card played since the player's previous turn.

ENCODING_VERSION = 2            # raise on every layout change: saved with datasets, so old encodings can't mix in
HISTORY_SLOTS = 32              # most recent calls, newest first; the longest bidding measured had 29 calls
SCORE_SCALE = 41                # goal of the basic game; scores are divided by it
SEATS = ("self", "left", "partner", "right")
NUM_LEVELS = game.MAX_BID - game.MIN_BID + 1


def _layout(sizes: dict[str, int]) -> tuple[dict[str, int], int]:
    # start offset of every section, and the total length
    offsets, pos = {}, 0
    for name, size in sizes.items():
        offsets[name] = pos
        pos += size
    return offsets, pos


# one call: who made it, then either a bid (level + strain) or a word call
CALL_SIZES = dict(who=4, level=NUM_LEVELS, strain=len(game.Trumps), word=len(game.WordCall))
CALL_OFFSET, CALL_SIZE = _layout(CALL_SIZES)

SIZES = dict(
    phase=2,                            # bidding / playing; both 0 once the round is over
    hand=52,                            # own cards, by card action
    start=4,                            # who started the bidding (left of the dealer)
    dakek_first=4,                      # the dakek that changes the rules: bid order and minimum bid
    dakek_all=4,                        # every seat holding a dakek
    contract_level=NUM_LEVELS,          # highest bid so far (the contract while playing): 7..13
    contract_strain=len(game.Trumps),   # its strain; while playing this is the trump
    bidder=4,                           # who made it
    multiplier=2,                       # doubled, quadrupled
    history=HISTORY_SLOTS * CALL_SIZE,  # slot 0 = most recent call; the oldest drop out beyond HISTORY_SLOTS
    trick_leader=4,                     # playing only: who led the current trick (= won the last one)
    trick=4 * 52,                       # current trick: per seat, the card it played
    last_trick=4 * 52,                  # previous trick, same layout
    tricks_won=4,                       # per seat, divided by 13
    scores=2,                           # own team, then the opponents, divided by SCORE_SCALE
)
OFFSET, ACTOR_ENCODING_SIZE = _layout(SIZES)

# The critic's input is the seat's encoding followed by what the seat can't see. Training only: the policy never gets it.
# With every hand and every played card known, the state is complete, so the critic needs no memory.
CRITIC_SIZES = dict(
    other_hands=3 * 52,                 # cards still held by left, partner, right
    played=4 * 52,                      # per seat (self, left, partner, right): every card it has played this round
)
CRITIC_OFFSET, CRITIC_EXTRA_SIZE = _layout(CRITIC_SIZES)
CRITIC_ENCODING_SIZE = ACTOR_ENCODING_SIZE + CRITIC_EXTRA_SIZE


def _call_indices(base: int, who: int, call: int) -> list[int]:
    if call in game.BID_ACTIONS:
        return [base + CALL_OFFSET["who"] + who,
                base + CALL_OFFSET["level"] + game.bid_count(call) - game.MIN_BID,
                base + CALL_OFFSET["strain"] + game.bid_trump(call)]
    return [base + CALL_OFFSET["who"] + who, base + CALL_OFFSET["word"] + call - game.WORD_ACTIONS.start]


def _winning_index(trick: tuple[int, ...], trump: game.Trumps) -> int:
    # position of the winning card in a completed trick; same rule as TarneebRound._trick_winner
    cards_played = [game.action_to_card(card) for card in trick]
    lead_suit = cards_played[0].suit

    def strength(i: int) -> tuple[bool, bool, int]:
        card = cards_played[i]
        return card.suit == trump, card.suit == lead_suit, card.rank

    return max(range(len(trick)), key=strength)


def encode(obs: Observation) -> np.ndarray:
    v = np.zeros(ACTOR_ENCODING_SIZE, dtype=np.float32)
    ones = []                           # indices set to 1, written in one go at the end

    def rel(seat: int) -> int:
        return (seat - obs.seat) % 4

    if obs.phase != Phase.DONE:
        ones.append(OFFSET["phase"] + obs.phase)
    ones += [OFFSET["hand"] + card for card in obs.hand]
    ones.append(OFFSET["start"] + rel(obs.start_player))
    if obs.dakeks:
        ones.append(OFFSET["dakek_first"] + rel(obs.dakeks[0]))
        ones += [OFFSET["dakek_all"] + rel(seat) for seat in obs.dakeks]

    if obs.highest_bid is not None:
        ones.append(OFFSET["contract_level"] + game.bid_count(obs.highest_bid) - game.MIN_BID)
        ones.append(OFFSET["contract_strain"] + game.bid_trump(obs.highest_bid))
        bidder = next(seat for seat in range(4) if obs.highest_bid in obs.calls[seat])
        ones.append(OFFSET["bidder"] + rel(bidder))
    if obs.multiplier > 1:
        ones.append(OFFSET["multiplier"] + (0 if obs.multiplier == 2 else 1))

    for slot, (seat, call) in enumerate(reversed(obs.call_history[-HISTORY_SLOTS:])):
        ones += _call_indices(OFFSET["history"] + slot * CALL_SIZE, rel(seat), call)

    if obs.phase == Phase.PLAYING:
        ones.append(OFFSET["trick_leader"] + rel(obs.trick_leader))
        for i, card in enumerate(obs.curr_trick):
            ones.append(OFFSET["trick"] + rel(obs.trick_leader + i) * 52 + card)
        if obs.last_trick:
            # the current leader won the last trick, so the winning card tells who led it
            last_leader = obs.trick_leader - _winning_index(obs.last_trick, obs.trump)
            for i, card in enumerate(obs.last_trick):
                ones.append(OFFSET["last_trick"] + rel(last_leader + i) * 52 + card)

    v[ones] = 1
    for seat, won in enumerate(obs.tricks_won):
        v[OFFSET["tricks_won"] + rel(seat)] = won / game.NUM_TRICKS
    own_team = obs.seat % 2
    v[OFFSET["scores"]] = obs.scores[own_team] / SCORE_SCALE
    v[OFFSET["scores"] + 1] = obs.scores[1 - own_team] / SCORE_SCALE
    return v


def encode_critic(obs: Observation, hands: list[list[cards.Card]], played: list[list[int]]) -> np.ndarray:
    # hands and played as TarneebRound keeps them (round_.hands, round_.played): by absolute seat
    extra = np.zeros(CRITIC_EXTRA_SIZE, dtype=np.float32)
    ones = []
    for r in range(1, 4):               # relative seat: 1 = left, 2 = partner, 3 = right; own hand is in encode(obs)
        hand = hands[(obs.seat + r) % 4]
        ones += [CRITIC_OFFSET["other_hands"] + (r - 1) * 52 + game.card_action(card.rank, card.suit) for card in hand]
    for r in range(4):
        ones += [CRITIC_OFFSET["played"] + r * 52 + card for card in played[(obs.seat + r) % 4]]
    extra[ones] = 1
    return np.concatenate([encode(obs), extra])


def describe(v: np.ndarray) -> str:
    # an encoding in words, e.g. to check saved data by eye
    def hot(name: str) -> list[int]:
        return [int(i) for i in np.flatnonzero(v[OFFSET[name]:OFFSET[name] + SIZES[name]])]

    def seats(name: str) -> str:
        return " ".join(SEATS[i] for i in hot(name)) or "-"

    def cards_by_seat(name: str) -> str:
        return " ".join(f"{SEATS[i // 52]}:{game.action_to_str(i % 52)}" for i in hot(name)) or "-"

    calls = []
    for slot in range(HISTORY_SLOTS):
        part = v[OFFSET["history"] + slot * CALL_SIZE:OFFSET["history"] + (slot + 1) * CALL_SIZE]
        if not part.any():
            break
        field = {name: int(np.argmax(part[start:start + CALL_SIZES[name]])) for name, start in CALL_OFFSET.items()}
        word = part[CALL_OFFSET["word"]:].any()
        call = (game.word_action(game.WordCall(field["word"])) if word
                else game.bid_action(game.MIN_BID + field["level"], game.Trumps(field["strain"])))
        calls.append(f"{SEATS[field['who']]}:{game.action_to_str(call)}")

    level, strain = hot("contract_level"), hot("contract_strain")
    contract = f"{game.MIN_BID + level[0]}{game.TRUMP_SYMBOLS[game.Trumps(strain[0])]} by {seats('bidder')}" if level else "-"
    multiplier = {(): "", (0,): " doubled", (1,): " quadrupled"}[tuple(hot("multiplier"))]
    return "\n".join([
        f"phase {' '.join(Phase(i).name for i in hot('phase')) or 'DONE'} | start {seats('start')} | "
        f"dakek {seats('dakek_first')} (all: {seats('dakek_all')})",
        "hand " + " ".join(game.action_to_str(i) for i in hot("hand")),
        f"contract {contract}{multiplier}",
        "calls, newest first: " + (" ".join(calls) or "-"),
        f"trick (led by {seats('trick_leader')}): {cards_by_seat('trick')} | last trick: {cards_by_seat('last_trick')}",
        "tricks won " + " ".join(f"{SEATS[i]} {round(x * game.NUM_TRICKS)}" for i, x in
                                 enumerate(v[OFFSET["tricks_won"]:OFFSET["tricks_won"] + 4])),
        f"scores own {v[OFFSET['scores']] * SCORE_SCALE:.0f}, opponents {v[OFFSET['scores'] + 1] * SCORE_SCALE:.0f}",
    ])
