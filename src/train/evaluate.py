import random
from collections.abc import Generator

import numpy as np

from agents import HeuristicAgent
from model.networks import TarneebPolicyNet
from tarneeb import game
from tarneeb.cards import Card, Deck
from tarneeb.game import Phase, TarneebRound
from train.rollout import Request, make_request, play_side_by_side


def _evaluation_round(start_player: int, hands: list[list[Card]], rl_team: int, heuristic: HeuristicAgent,
                      rl_calls: bool) -> Generator[Request, tuple[int, float], int]:
    # one round, the network on the seats of rl_team; returns the RL team's points minus the heuristic team's
    round_ = TarneebRound(start_player, hands)
    while not round_.is_over():
        obs = round_.observation(round_.current_player)
        legal_actions = round_.legal_actions()
        bidding = obs.phase == Phase.BIDDING
        if obs.seat % 2 != rl_team or (bidding and not rl_calls):
            action = heuristic.act(obs, legal_actions)
        else:
            logit_index, _ = yield make_request(obs, legal_actions)
            action = logit_index + (game.BID_ACTIONS.start if bidding else 0)
        round_.step(action)
    points = round_.result()
    return points[rl_team] - points[1 - rl_team]


def evaluation(policy: TarneebPolicyNet, num_deals: int = 200, seed: int = 42,
               rl_calls: bool = False) -> tuple[float, float]:
    # duplicate: every deal twice with the teams swapped; returns the mean and the standard error, over the deals,
    # of the RL team's points minus the heuristic team's per round
    # rl_calls False: the heuristic bids on all four seats, so only the card play differs
    # all rounds are played side by side, on the policy's device
    deal_rng = random.Random(seed)
    rounds = []
    for _ in range(num_deals):
        start_player = deal_rng.randrange(4)
        deck = Deck()
        deck.shuffle(deal_rng)
        hands = deck.deal()
        heuristic_seed = deal_rng.random()
        for rl_team in range(2):
            heuristic = HeuristicAgent(random.Random(heuristic_seed))  # the same random numbers in both orientations
            rounds.append(_evaluation_round(start_player, hands, rl_team, heuristic, rl_calls))
    deal_diffs = np.array(play_side_by_side(policy, rounds)).reshape(num_deals, 2).mean(axis=1)
    mean = np.mean(deal_diffs)
    se = np.std(deal_diffs, ddof=1) / np.sqrt(num_deals)
    return float(mean), float(se)
