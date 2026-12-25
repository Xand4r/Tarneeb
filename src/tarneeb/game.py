import random
from collections.abc import Sequence
from enum import IntEnum
from typing import NamedTuple, Protocol

from tarneeb import cards

MIN_BID, MAX_BID = 7, 13
NUM_TRICKS = 13                 # tricks per round

class Phase(IntEnum):
    BIDDING = 0
    PLAYING = 1
    DONE = 2

class Trumps(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3
    SANS = 4

TRUMP_SYMBOLS = {Trumps.HEARTS: "♥", Trumps.DIAMONDS: "♦", Trumps.SPADES: "♠", Trumps.CLUBS: "♣", Trumps.SANS: "☼"}

assert all(Trumps[s.name] == s for s in cards.Suit)

class WordCall(IntEnum):
    JUSTDAKEK = 0
    HELPER = 1
    PASS = 2
    JUSTINHELPER = 3
    JUSTINPASS = 4
    ASKDOUBLE = 5
    DOUBLE = 6
    QUADRUPLE = 7
    NOQUADRUPLE = 8
    YES = 9
    NO = 10

#action space: every move in the game is one int
CARD_ACTIONS = range(0, 52)
BID_ACTIONS  = range(52, 52 + (MAX_BID - MIN_BID + 1) * len(Trumps))
WORD_ACTIONS = range(BID_ACTIONS.stop, BID_ACTIONS.stop + len(WordCall))
NUM_ACTIONS  = WORD_ACTIONS.stop
NUM_CARDS    = len(CARD_ACTIONS)                      # card-play output size
NUM_CALLS    = len(BID_ACTIONS) + len(WORD_ACTIONS)   # bidding output size: index = action - BID_ACTIONS.start

def card_action(rank: int, suit: cards.Suit) -> int:
    return CARD_ACTIONS[(rank - 2) * len(cards.Suit) + suit]

def _build_card_table() -> list[cards.Card]:
    # filled via card_action, so the table always matches the encoding
    table = [None] * len(CARD_ACTIONS)
    for card in cards.Deck().cards:
        table[card_action(card.rank, card.suit)] = card
    return table

CARDS_BY_ACTION = _build_card_table()

def action_to_card(action: int) -> cards.Card:
    return CARDS_BY_ACTION[action - CARD_ACTIONS.start]

def winning_index(trick: Sequence[cards.Card], trump: Trumps | None) -> int:
    # position of the card that wins the trick so far: any trump > lead suit > other suits;
    # within the same group the higher rank wins. The engine, the encoding and the HeuristicAgent all use it
    lead_suit = trick[0].suit

    def strength(card: cards.Card) -> tuple[bool, bool, int]:
        return card.suit == trump, card.suit == lead_suit, card.rank

    strengths = [strength(card) for card in trick]
    return strengths.index(max(strengths))

def bid_action(count: int, trump: Trumps) -> int:
    return BID_ACTIONS[(count - MIN_BID) * len(Trumps) + trump]

def bid_count(action: int) -> int:
    return MIN_BID + (action - BID_ACTIONS.start) // len(Trumps)

def bid_trump(action: int) -> Trumps:
    return Trumps((action - BID_ACTIONS.start) % len(Trumps))

def word_action(call: WordCall) -> int:
    return WORD_ACTIONS[call]

def action_to_str(action: int) -> str:
    if action in CARD_ACTIONS:
        return str(action_to_card(action))
    if action in BID_ACTIONS:
        return f"{bid_count(action)}{TRUMP_SYMBOLS[bid_trump(action)]}"
    return WordCall(action - WORD_ACTIONS.start).name

DAKEK_MIN_BID = bid_action(10, Trumps.SANS)
GAME_MIN_BID = bid_action(7, Trumps.CLUBS)

# kaboot = the bidding team wins all tricks; both are multiplied by Double / Quadruple
KABOOT_POINTS = 16              # with any bid below MAX_BID
KABOOT_BID_POINTS = 26          # with a bid of MAX_BID


class Observation(NamedTuple):
    # everything one seat can see at the table; cards and calls are action ints, seats are absolute
    seat: int
    phase: Phase
    hand: tuple[int, ...]
    start_player: int
    dakeks: tuple[int, ...]                 # seats holding a dakek, first one after the dealer first; empty if none
    calls: tuple[tuple[int, ...], ...]      # per seat, in the order that seat made them
    call_history: tuple[tuple[int, int], ...]   # (seat, call) for every call, in the order they were made
    highest_bid: int | None
    multiplier: int                         # 1, 2 after DOUBLE, 4 after QUADRUPLE
    trump: Trumps | None
    trick_leader: int | None
    curr_trick: tuple[int, ...]             # in play order, starting with trick_leader
    last_trick: tuple[int, ...]             # previous completed trick, in play order; empty before the first one
    tricks_won: tuple[int, ...]             # per seat
    scores: tuple[int, int]                 # match score per team (team = seat % 2) before this round


class Agent(Protocol):
    # anything with this method can play a seat: random bot, human, neural network
    def act(self, observation: Observation, legal_actions: list[int]) -> int: ...


class TarneebGame:
    def __init__(self, goal: int, team_1_points: int, team_2_points: int, dealer: int, rng: random.Random | None) -> None:
        self.goal = goal
        self.team_1_points = team_1_points
        self.team_2_points = team_2_points
        self.dealer = dealer % 4
        self.rng = rng if rng is not None else random.Random()

    def play(self, agents: list[Agent]) -> int:
        # agents[seat] chooses the moves for that seat; returns the winning team
        while self.team_1_points < self.goal and self.team_2_points < self.goal:
            start_player = (self.dealer + 1) % 4
            deck = cards.Deck()
            deck.shuffle(self.rng)
            hands = deck.deal()
            curr_round = TarneebRound(start_player, hands, scores=(self.team_1_points, self.team_2_points))

            while not curr_round.is_over():
                seat = curr_round.current_player
                action = agents[seat].act(curr_round.observation(seat), curr_round.legal_actions())
                curr_round.step(action)

            if curr_round.highest_bid is not None:   # no bid -> redeal with the same dealer
                self.dealer = start_player
                res = curr_round.result()
                self.team_1_points += res[0]
                self.team_2_points += res[1]

        return 0 if self.team_1_points > self.team_2_points else 1

class TarneebRound:
    def __init__(self, start_player: int, hands: list[list[cards.Card]], scores: tuple[int, int] = (0, 0)) -> None:
        # fresh round from the match: trusted input, no validation
        self.scores = scores                    # match score, only passed through to the observations
        self.game_phase = Phase.BIDDING
        self.start_player = start_player
        self.hands = [list(h) for h in hands]
        self.won_tricks = [[] for _ in range(4)]
        self.calls = [[] for _ in range(4)]
        self.call_history: list[tuple[int, int]] = []   # (seat, call) in the order they were made
        self.last_call: int | None = None       # most recent call by any seat
        self.highest_bid: int | None = None
        self.call_counter = 0                   # a bid counts as 1, each normal word call +1; bidding ends at 4
        self.multiplier = 1                     # 2 after DOUBLE, 4 after QUADRUPLE
        self.trump: Trumps | None = None
        self.dakeks = self.check_dakeks()       # only the first one changes the rules
        self.bid_order = self._make_initial_bid_order()
        self.curr_trick = []
        self.last_trick = []
        self.trick_leader: int | None = None    # set when bidding ends, then the winner of each trick
        self.played = [[] for _ in range(4)]    # card actions per seat, in play order; not observable, kept for training
        self.current_player: int = self.bid_order[0]    # seat to move next; step() updates it via _update_current_player()

    @classmethod
    def from_state(cls, start_player, hands, won_tricks, calls, highest_bid, phase, dakeks,
                   trick_leader=None, played=None, scores=(0, 0), last_call=None,
                   current_player=None, call_counter=0, multiplier=1) -> "TarneebRound":
        # once a bid has been made, the turn can't be worked out from the calls
        if phase == Phase.BIDDING and highest_bid is not None and current_player is None:
            raise ValueError("current_player is needed after the first bid")
        r = cls(start_player, hands, scores)
        r.won_tricks = [list(w) for w in won_tricks]
        r.calls = [list(call) for call in calls]
        r.call_history = cls._replay_call_order(start_player, hands, dakeks, calls)
        r.last_call = last_call
        if played is not None:
            r.played = [list(p) for p in played]
        r.highest_bid = highest_bid
        r._validate()
        r.game_phase = phase
        if phase == Phase.PLAYING:
            r.trump = bid_trump(highest_bid)
        r.dakeks = list(dakeks)
        r.trick_leader = trick_leader
        r.bid_order = r._make_initial_bid_order()
        r.call_counter = call_counter
        r.multiplier = multiplier
        if current_player is not None:
            r.current_player = current_player
        else:
            r._update_current_player()
        return r

    @classmethod
    def _replay_call_order(cls, start_player, hands, dakeks, calls) -> list[tuple[int, int]]:
        # the turn rules decide who calls next, so replaying the calls on a fresh round gives their order
        replay = cls(start_player, hands)
        replay.dakeks = list(dakeks)
        replay.bid_order = replay._make_initial_bid_order()
        replay._update_current_player()
        remaining = [list(c) for c in calls]
        while any(remaining):
            seat = replay.current_player
            if replay.game_phase != Phase.BIDDING or not remaining[seat]:
                raise ValueError("the calls don't fit the turn order")
            replay.step(remaining[seat].pop(0))     # also raises if a call wasn't legal at that point
        return replay.call_history

    def _validate(self) -> None:
        if len(self.hands) != 4 or len(self.won_tricks) != 4:
            raise ValueError("expected 4 hands and 4 won-trick lists")
        if len({len(h) for h in self.hands}) != 1:
            raise ValueError("hands have different lengths")
        if any(len(w) % 4 for w in self.won_tricks):
            raise ValueError("won tricks are not multiples of 4 cards")

        all_cards = [c for h in self.hands for c in h] + [c for w in self.won_tricks for c in w]
        if len(all_cards) != len(set(all_cards)):
            raise ValueError("duplicate cards")
        if set(all_cards) != set(cards.Deck().cards):
            raise ValueError("cards don't match a full deck")

    def check_dakeks(self) -> list[int]:
        dakeks = []
        for i in range(4):
            seat = (self.start_player + i) % 4
            points = sum(max(card.rank - 10, 0) for card in self.hands[seat])
            if points < 4:
                dakeks.append(seat)
        return dakeks

    def _make_initial_bid_order(self) -> list[int]:
        if not self.dakeks:
            return [(self.start_player + i) % 4 for i in range(4)]
        d = self.dakeks[0]
        # both opponents, then the dakek player's partner, then the dakek player last
        return [(d + 1) % 4, (d + 3) % 4, (d + 2) % 4, d]

    def _update_current_player(self) -> None:
        # call at the end of step(), after the move has been applied
        if self.game_phase == Phase.BIDDING:
            if self.last_call in [word_action(WordCall.ASKDOUBLE), word_action(WordCall.YES), word_action(WordCall.NO),
                                  word_action(WordCall.NOQUADRUPLE)]:
                self.current_player = (self.current_player + 2) % 4
                return
            calls_made = sum(len(c) for c in self.calls)
            if self.highest_bid is not None:
                self.current_player = (self.current_player + 1) % 4
            else:
                self.current_player = self.bid_order[calls_made % 4]
        elif self.game_phase == Phase.PLAYING:
            self.current_player = (self.trick_leader + len(self.curr_trick)) % 4

    def is_over(self) -> bool:
        return self.game_phase == Phase.DONE

    def legal_actions(self) -> list[int]:
        if self.game_phase == Phase.BIDDING:
            return self._legal_bidding_actions()
        if self.game_phase == Phase.PLAYING:
            return self._legal_card_actions()
        return []

    def _legal_bidding_actions(self) -> list[int]:
        if self.last_call == word_action(WordCall.ASKDOUBLE):
            return [word_action(WordCall.YES), word_action(WordCall.NO)]
        if self.last_call == word_action(WordCall.DOUBLE) or self.last_call == word_action(WordCall.NOQUADRUPLE):
            return [word_action(WordCall.NOQUADRUPLE), word_action(WordCall.QUADRUPLE)]
        min_bid = DAKEK_MIN_BID if self.dakeks else GAME_MIN_BID
        if self.highest_bid is not None:
            min_bid = max(min_bid, self.highest_bid + 1)

        # the normal word calls follow directly after the bids and end before ASKDOUBLE,
        # so this covers all higher bids + every normal word call
        actions = list(range(min_bid, word_action(WordCall.ASKDOUBLE)))

        # doubling is only valid if the enemy team has the highest bid
        if self.highest_bid is not None and self.bidding_team() != self.current_player % 2:
            # the partner has just answered: no asking again
            if self.last_call not in (word_action(WordCall.YES), word_action(WordCall.NO)):
                actions.append(word_action(WordCall.ASKDOUBLE))
            actions.append(word_action(WordCall.DOUBLE))
        return actions

    def _legal_card_actions(self) -> list[int]:
        hand = self.hands[self.current_player]
        if self.curr_trick:
            cur_suit = self.curr_trick[0].suit
            following = [card for card in hand if card.suit == cur_suit]
            if following:
                hand = following
        return [card_action(card.rank, card.suit) for card in hand]

    def _trick_winner(self) -> int:
        return (self.trick_leader + winning_index(self.curr_trick, self.trump)) % 4

    def step(self, action: int) -> None:
        if action not in self.legal_actions():
            raise ValueError("invalid action")

        if self.game_phase == Phase.BIDDING:
            previous_call = self.last_call
            self.calls[self.current_player].append(action)
            self.call_history.append((self.current_player, action))
            self.last_call = action
            if action in BID_ACTIONS:
                self.highest_bid = action
                self.trick_leader = self.current_player
                self.call_counter = 1
            elif action < word_action(WordCall.ASKDOUBLE):   # normal word call
                self.call_counter += 1
            elif action == word_action(WordCall.DOUBLE):
                self.multiplier = 2
            elif action == word_action(WordCall.QUADRUPLE):
                self.multiplier = 4

            # after a double the bidding ends with a quadruple, or when both players of the bidding team decline
            quadrupled = action == word_action(WordCall.QUADRUPLE)
            nobody_quadruples = action == previous_call == word_action(WordCall.NOQUADRUPLE)
            if self.call_counter == 4 or quadrupled or nobody_quadruples:
                if self.highest_bid is None:
                    self.game_phase = Phase.DONE     # redeal: no points
                else:
                    self.trump = bid_trump(self.highest_bid)
                    self.game_phase = Phase.PLAYING

        elif self.game_phase == Phase.PLAYING:
            card = action_to_card(action)
            self.curr_trick.append(card)
            self.hands[self.current_player].remove(card)
            self.played[self.current_player].append(action)
            if len(self.curr_trick) == 4:
                trick_winner = self._trick_winner()
                self.won_tricks[trick_winner] += self.curr_trick
                self.last_trick = self.curr_trick
                self.curr_trick = []
                self.trick_leader = trick_winner
                #at end of trick all hands have same length
                if not self.hands[self.current_player]:
                    self.game_phase = Phase.DONE

        self._update_current_player()

    def bidding_team(self) -> int:
        # bids only ever rise, so the highest bid appears in exactly one seat's call list
        for seat in range(4):
            if self.highest_bid in self.calls[seat]:
                return seat % 2
        raise ValueError("no bid has been made")

    def observation(self, seat: int) -> Observation:
        # only this seat's hand and everything else public at the table. Tuples so agents can't change the game
        return Observation(
            seat=seat,
            phase=self.game_phase,
            hand=tuple(card_action(card.rank, card.suit) for card in self.hands[seat]),
            start_player=self.start_player,
            dakeks=tuple(self.dakeks),
            calls=tuple(tuple(c) for c in self.calls),
            call_history=tuple(self.call_history),
            highest_bid=self.highest_bid,
            multiplier=self.multiplier,
            trump=self.trump,
            trick_leader=self.trick_leader,
            curr_trick=tuple(card_action(card.rank, card.suit) for card in self.curr_trick),
            last_trick=tuple(card_action(card.rank, card.suit) for card in self.last_trick),
            tricks_won=tuple(len(w) // 4 for w in self.won_tricks),
            scores=self.scores,
        )

    def result(self) -> tuple[int, int]:
        if self.highest_bid is None:  # redeal
            return 0, 0
        tricks = [(len(self.won_tricks[t]) + len(self.won_tricks[t + 2])) // 4 for t in range(2)]
        bidders = self.bidding_team()
        defenders = 1 - bidders
        call = bid_count(self.highest_bid)

        points = [0, 0]
        if tricks[bidders] >= call:
            if tricks[bidders] == NUM_TRICKS and call == MAX_BID:
                points[bidders] = KABOOT_BID_POINTS * self.multiplier
            elif tricks[bidders] == NUM_TRICKS:
                points[bidders] = KABOOT_POINTS * self.multiplier
            else:
                points[bidders] = tricks[bidders] * self.multiplier
        else:
            points[bidders] = -call * self.multiplier
            points[defenders] = tricks[defenders]
        return points[0], points[1]




