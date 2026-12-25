import math
import random
from collections import Counter

from tarneeb import game, cards

# card values for HeuristicAgent._tricks_per_trump
JACK, QUEEN, ACE = 11, 12, 14
HIGH_CARD_VALUES = {14: 1.0, 13: 0.85, 12: 0.5}     # A, K, Q in side suits and in Sans
LONG_SUIT = 5                   # from this many cards on, low cards win tricks too because the others run out
LONG_TRUMP_VALUE = 0.7          # value per card from the 5th one on
LONG_SANS_VALUE = 0.5           # lower, because in Sans you first have to get the lead

# calls the HeuristicAgent looks at
HELPER = game.word_action(game.WordCall.HELPER)
PASS = game.word_action(game.WordCall.PASS)
JUSTDAKEK = game.word_action(game.WordCall.JUSTDAKEK)
JUSTINHELPER = game.word_action(game.WordCall.JUSTINHELPER)
JUSTINPASS = game.word_action(game.WordCall.JUSTINPASS)
ASKDOUBLE = game.word_action(game.WordCall.ASKDOUBLE)
DOUBLE = game.word_action(game.WordCall.DOUBLE)
YES = game.word_action(game.WordCall.YES)
NO = game.word_action(game.WordCall.NO)
QUADRUPLE = game.word_action(game.WordCall.QUADRUPLE)
NOQUADRUPLE = game.word_action(game.WordCall.NOQUADRUPLE)

# call scores for HeuristicAgent:
WORD_SCORE = -0.5               # the word call that fits the hand; bids score above it if we expect to make them
UNLIKELY = -20.0                # all other calls; not -inf, because that would make the KL penalty infinite
BID_SCALE = 2.0                 # score per trick above or below what the bid needs
SANS_RISK = 1.0                 # extra tricks needed for Sans, because it is harder to predict
ALLROUNDER_BONUS = 3.0          # a first HELPER into blank scores this much above WORD_SCORE: the partner chooses the trump
OVERBID_MARGIN = 2.0            # bidding over the own partner needs this many tricks more: it only adds risk
# calls that also fit when the word call does, and how much lower they score: JUSTINHELPER and PASS are less
# precise, JUSTINPASS instead of PASS is more extreme, JUSTDAKEK says even more but also tells the opponents more
ALTERNATIVE_CALLS = {HELPER: {JUSTINHELPER: 2.0}, PASS: {JUSTINPASS: 2.0}, JUSTINPASS: {PASS: 2.0, JUSTDAKEK: 1.5}}

# when a hand is good enough for a word call, see HeuristicAgent._word_call
HELPER_TRICKS = 3.5             # HELPER without a bid from the partner: average tricks over all trumps ...
HELPER_SUITS = 3                # ... or a picture card (jack or higher) in this many suits ...
HELPER_POINTS = 12              # ... and at least this many high-card points
GOOD_SUIT_TRICKS = 4.5          # JUSTINHELPER without a bid: tricks with the own best suit as trump
TRUMP_LENGTH = 5                # HELPER for the partner's trump: this many cards in it ...
TRUMP_RANK = QUEEN              # ... or one card of at least this rank
SIDE_TRICKS = 1.25              # JUSTINHELPER for the partner's bid: tricks without good trump cards
WEAK_HAND_POINTS = 4            # JUSTINPASS: at most this many high-card points, close to a dakek (less than 4)

# doubling, see HeuristicAgent._double_scores and _multiplier_scores; NO and NOQUADRUPLE score WORD_SCORE
ASK_MARGIN = 0.5                # ASKDOUBLE if the own tricks with their trump reach half of what beats their bid plus this
YES_MARGIN = 0.5                # YES if the own tricks are at most this far below that half: together they beat the bid
DOUBLE_MARGIN = 1.0             # DOUBLE if own tricks + trust beat their bid by at least this many tricks
QUADRUPLE_MARGIN = 1.0          # QUADRUPLE if the team expects at least this many tricks more than the bid

# trust = tricks we expect the partner to add: a base value, changed by every call the partner makes
BASE_TRUST = 3.0
DAKEK_TRUST = 2.0               # base in a dakek round: more careful, because a failed bid costs at least 10 points
DAKEK_HAND_TRUST = 0.0          # base if the partner holds a dakek: their hand adds almost nothing
DEFENSE_TRUST = 2.0             # base for doubling: tricks the partner adds with the opponents' trump
HELPER_TRUST = 1.0              # added for every HELPER, because each one promises more
JUSTINHELPER_TRUST = 0.5        # counts once
PASS_TRUST = {PASS: -0.5, JUSTINPASS: -1.5, JUSTDAKEK: -2.0}       # only once in total: the worst one the partner called
ANSWER_TRUST = {YES: 1.0, NO: -0.5}                 # the partner's answer to our ASKDOUBLE, only for doubling; last one counts


def tricks_to_beat(bid: int) -> int:
    # tricks the defenders need so that the bidding team falls short
    return game.NUM_TRICKS + 1 - game.bid_count(bid)


class HeuristicAgent:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def act(self, observation: game.Observation, legal_actions: list[int]) -> int:
        game_phase = observation.phase
        if game_phase == game.Phase.BIDDING:
            return self.calling(observation, legal_actions)
        else:
            return self.playing(observation, legal_actions)

    def calling(self, obs: game.Observation, legal_actions: list[int]) -> int:
        scores = self.call_scores(obs, legal_actions)
        probs = self.call_probs(scores)
        return self.rng.choices(legal_actions, weights=probs)[0]

    def call_probs(self, scores: list[float]) -> list[float]:
        # softmax: e^score, divided by the sum. Subtracting the highest score first gives the same result,
        # but keeps exp() from overflowing
        top = max(scores)
        weights = [math.exp(score - top) for score in scores]
        total = sum(weights)
        return [weight / total for weight in weights]

    def playing(self, obs: game.Observation, legal_actions: list[int]) -> int:
        # simple card play: win tricks as cheaply as possible and don't waste high cards
        if not obs.curr_trick:
            return self._lead(obs, legal_actions)
        trick = [game.action_to_card(card) for card in obs.curr_trick]
        partner = (obs.seat + 2) % 4
        if (obs.trick_leader + game.winning_index(trick, obs.trump)) % 4 == partner:
            return self._lowest(obs, legal_actions)         # the partner wins the trick already
        # our card comes at position len(trick): it wins if winning_index points there
        winners = [card for card in legal_actions
                   if game.winning_index(trick + [game.action_to_card(card)], obs.trump) == len(trick)]
        return self._lowest(obs, winners or legal_actions)  # the cheapest card that wins, else the cheapest one

    def _lead(self, obs: game.Observation, legal_actions: list[int]) -> int:
        suit_length = Counter(game.action_to_card(card).suit for card in obs.hand)
        side_cards = [card for card in legal_actions if game.action_to_card(card).suit != obs.trump] or legal_actions
        aces = [card for card in side_cards if game.action_to_card(card).rank == ACE]
        if aces:
            # an ace only loses to a trump; in our shortest suit the opponents are the least likely to be void
            return min(aces, key=lambda card: suit_length[game.action_to_card(card).suit])
        longest = max(suit_length[game.action_to_card(card).suit] for card in side_cards)
        return self._lowest(obs, [card for card in side_cards if suit_length[game.action_to_card(card).suit] == longest])

    @staticmethod
    def _lowest(obs: game.Observation, actions: list[int]) -> int:
        # side-suit cards before trumps, lower ranks before higher ones
        def cost(card: int) -> tuple[bool, int]:
            card_ = game.action_to_card(card)
            return card_.suit == obs.trump, card_.rank

        return min(actions, key=cost)

    def call_scores(self, obs: game.Observation, legal_actions: list[int]) -> list[float]:
        # one score per legal action, in the same order
        if YES in legal_actions or QUADRUPLE in legal_actions:  # partner asked about doubling, or we were doubled
            return self._multiplier_scores(obs, legal_actions)
        return self._regular_scores(obs, legal_actions)

    def _regular_scores(self, obs: game.Observation, legal_actions: list[int]) -> list[float]:
        # legal_actions starts at the minimum bid, so the first five are the lowest bid of each trump
        lowest_bids = {game.bid_trump(bid): bid for bid in legal_actions[:len(game.Trumps)] if bid in game.BID_ACTIONS}
        tricks = self._tricks_per_trump(obs)
        trust = self._trust(obs)

        partner_calls = obs.calls[(obs.seat + 2) % 4]
        partner_bids = [call for call in partner_calls if call in game.BID_ACTIONS]
        partner_trump = game.bid_trump(partner_bids[-1]) if partner_bids else None     # None = blank

        # a bid over the partner's highest bid scores nothing extra, so it needs a much better hand
        overbid = BID_SCALE * OVERBID_MARGIN if obs.highest_bid in partner_calls else 0.0
        scores = {bid: self._bid_score(bid, tricks, trust) - overbid for bid in lowest_bids.values()}
        word_call = self._word_call(obs, tricks, lowest_bids, partner_trump)
        scores[word_call] = WORD_SCORE
        first_in_team = not obs.calls[obs.seat] and not partner_calls
        if word_call == HELPER and first_in_team:
            # all-rounder: let the partner choose the trump, unless a bid is clearly better; only while they still get a turn
            scores[HELPER] = WORD_SCORE + ALLROUNDER_BONUS
        # PASS after own HELPERs is a stop ("can't go higher"), not a weak hand, so it gets no alternative
        stop = word_call == PASS and HELPER in obs.calls[obs.seat]
        for alternative, gap in ({} if stop else ALTERNATIVE_CALLS.get(word_call, {})).items():
            # into a partner's bid JUSTINHELPER means "not in your trump", which a HELPER hand can't say
            if alternative != JUSTINHELPER or partner_trump is None:
                scores[alternative] = scores[word_call] - gap
        if DOUBLE in legal_actions:                 # the opponents have the highest bid
            scores.update(self._double_scores(obs, tricks, legal_actions))
        return [scores.get(action, UNLIKELY) for action in legal_actions]

    def _double_scores(self, obs: game.Observation, tricks: list[float], legal_actions: list[int]) -> dict[int, float]:
        # ASKDOUBLE if the own hand alone is strong in their trump, DOUBLE if the team (own hand + trust) beats their bid
        own = tricks[game.bid_trump(obs.highest_bid)]
        beat_bid = tricks_to_beat(obs.highest_bid)
        trust = self._trust(obs, defending=True)
        scores = {DOUBLE: BID_SCALE * (own + trust - beat_bid - DOUBLE_MARGIN)}
        if ASKDOUBLE in legal_actions and ASKDOUBLE not in obs.calls[obs.seat]:     # ask only once per round
            scores[ASKDOUBLE] = BID_SCALE * (own - (beat_bid / 2 + ASK_MARGIN))
        return scores

    def _multiplier_scores(self, obs: game.Observation, legal_actions: list[int]) -> list[float]:
        # answers the partner's ASKDOUBLE (YES / NO) or the opponents' DOUBLE (QUADRUPLE / NOQUADRUPLE)
        tricks = self._tricks_per_trump(obs)
        if YES in legal_actions:
            # the partner who asked carries the double, so a bit less than half of the tricks that beat the bid is enough
            needed = tricks_to_beat(obs.highest_bid) / 2 - YES_MARGIN
            scores = {YES: BID_SCALE * (tricks[game.bid_trump(obs.highest_bid)] - needed), NO: WORD_SCORE}
        else:
            # both players of the bidding team use the same rule: the team's tricks against the bid, plus a safety margin
            margin = self._bid_score(obs.highest_bid, tricks, self._trust(obs)) - BID_SCALE * QUADRUPLE_MARGIN
            scores = {QUADRUPLE: margin, NOQUADRUPLE: WORD_SCORE}
        return [scores[action] for action in legal_actions]

    def _word_call(self, obs: game.Observation, tricks: list[float], lowest_bids: dict[game.Trumps, int],
                   partner_trump: game.Trumps | None) -> int:
        # the word call that describes this hand best; its meaning depends on whether the partner has bid

        # after an own HELPER, PASS means: I can't cover half of the next bid
        if HELPER in obs.calls[obs.seat]:
            target = partner_trump if partner_trump is not None else game.Trumps(tricks.index(max(tricks)))
            if target not in lowest_bids or tricks[target] < game.bid_count(lowest_bids[target]) / 2:
                return PASS

        hand = [game.action_to_card(action) for action in obs.hand]
        points = sum(max(card.rank - 10, 0) for card in hand)
        best = max(tricks[:game.Trumps.SANS])   # tricks with the own best suit as trump
        if partner_trump is None:               # HELPER: a solid hand in general, JUSTINHELPER: only one good suit
            picture_suits = len({card.suit for card in hand if card.rank >= JACK})
            helper = (sum(tricks) / len(tricks) >= HELPER_TRICKS
                      or picture_suits >= HELPER_SUITS and points >= HELPER_POINTS)
            just_in_helper = best >= GOOD_SUIT_TRICKS
        elif partner_trump == game.Trumps.SANS: # no trump suit to support, so the tricks in Sans count
            helper = tricks[partner_trump] >= HELPER_TRICKS
            just_in_helper = best >= GOOD_SUIT_TRICKS
        else:                                   # HELPER: good cards in the trump, JUSTINHELPER: only in other suits
            ranks = [card.rank for card in hand if card.suit == partner_trump]
            helper = len(ranks) >= TRUMP_LENGTH or max(ranks, default=0) >= TRUMP_RANK
            just_in_helper = tricks[partner_trump] >= SIDE_TRICKS

        if helper:
            return HELPER
        if just_in_helper:
            return JUSTINHELPER
        return JUSTINPASS if points <= WEAK_HAND_POINTS else PASS

    def _trust(self, obs: game.Observation, defending: bool = False) -> float:
        # tricks we expect the partner to add, with our trump or (defending) with the opponents' trump;
        # worked out from the calls every time, so nothing has to be stored
        partner = (obs.seat + 2) % 4
        if partner in obs.dakeks:
            trust = DAKEK_HAND_TRUST
        elif defending:
            trust = DEFENSE_TRUST
        elif obs.dakeks:
            trust = DAKEK_TRUST
        else:
            trust = BASE_TRUST
        calls = obs.calls[partner]
        trust += HELPER_TRUST * calls.count(HELPER)
        if JUSTINHELPER in calls:
            trust += JUSTINHELPER_TRUST
        trust += min((change for call, change in PASS_TRUST.items() if call in calls), default=0.0)
        answers = [call for call in calls if call in ANSWER_TRUST]
        if defending and answers:               # the answer is about their trump, not about bidding our own
            trust += ANSWER_TRUST[answers[-1]]
        return max(trust, 0.0)

    def _bid_score(self, bid: int, tricks: list[float], trust: float) -> float:
        # how far the team's expected tricks are above (+) or below (-) what the bid needs
        trump = game.bid_trump(bid)
        needed = game.bid_count(bid)
        if trump == game.Trumps.SANS:
            needed += SANS_RISK
        return BID_SCALE * (tricks[trump] + trust - needed)

    def _tricks_per_trump(self, obs: game.Observation) -> list[float]:
        # tricks this hand should add to the team, for every trump (indexed by Trumps).
        # Sorts the hand and checks the support only once, then counts every trump
        ranks = [[] for _ in cards.Suit]
        for action in obs.hand:
            card = game.action_to_card(action)
            ranks[card.suit].append(card.rank)
        suits = [(ranks[suit], suit, self._suit_support(obs, suit)) for suit in cards.Suit if ranks[suit]]
        return [sum(self._suit_tricks(r, suit, trump, support) for r, suit, support in suits) for trump in game.Trumps]

    def _suit_tricks(self, ranks: list[int], suit: cards.Suit, trump: game.Trumps, support: int) -> float:
        # a card is protected if it is among the top n cards of its suit, n = own cards in that suit.
        # support moves n: a bid by the partner makes it one bigger, a bid by an opponent one smaller
        length = len(ranks)
        lowest_rank = 15 - max(length + support, 1)
        protected = [rank for rank in ranks if rank >= lowest_rank]
        long_cards = max(length - (LONG_SUIT - 1), 0)

        if suit == trump:
            tricks = len(protected) + LONG_TRUMP_VALUE * long_cards
        else:
            tricks = sum(HIGH_CARD_VALUES.get(rank, 0) for rank in protected)
            if trump == game.Trumps.SANS:
                # nobody can trump, so lower cards count too if they are in a chain (direct neighbour in the hand)
                chain = [rank for rank in protected if rank < QUEEN and (rank + 1 in ranks or rank - 1 in ranks)]
                tricks += len(chain) + LONG_SANS_VALUE * long_cards
        return min(tricks, length)

    def _suit_support(self, obs: game.Observation, suit: cards.Suit) -> int:
        # +1 if only the partner bid this suit, -1 if only the opponents did, otherwise 0
        def has_bid(seat: int) -> bool:
            return any(call in game.BID_ACTIONS and game.bid_trump(call) == suit for call in obs.calls[seat % 4])

        partner = has_bid(obs.seat + 2)
        opponents = has_bid(obs.seat + 1) or has_bid(obs.seat + 3)
        return int(partner) - int(opponents)
