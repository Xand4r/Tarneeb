import random

import numpy as np

from agents import HeuristicAgent, RLAgent
from model.networks import TarneebPolicyNet
from tarneeb.cards import Deck
from tarneeb.game import Phase, TarneebRound


def evaluation(policy: TarneebPolicyNet, num_deals: int = 200, seed: int = 42,
               rl_calls: bool = False) -> tuple[float, float]:
    # duplicate: every deal twice with the teams swapped; returns the mean and the standard error, over the deals,
    # of the RL team's points minus the heuristic team's per round
    # rl_calls False: the heuristic bids on all four seats, so only the card play differs
    deal_rng = random.Random(seed)
    rl_agent = RLAgent(policy)
    heuristic_agent = HeuristicAgent(random.Random())      # its rng gets reset for every round below
    seatings = [[rl_agent, heuristic_agent, rl_agent, heuristic_agent],    # RL is team 0 (seats 0 and 2)
                [heuristic_agent, rl_agent, heuristic_agent, rl_agent]]    # RL is team 1 (seats 1 and 3)
    deal_diffs = []
    for _ in range(num_deals):
        start_player = deal_rng.randrange(4)
        deck = Deck()
        deck.shuffle(deal_rng)
        hands = deck.deal()
        heuristic_seed = deal_rng.random()
        orientation_diffs = []
        for rl_team, seating in enumerate(seatings):
            heuristic_agent.rng = random.Random(heuristic_seed)    # the same random numbers in both orientations
            round_ = TarneebRound(start_player, hands)
            while not round_.is_over():
                seat = round_.current_player
                obs = round_.observation(seat)
                legal_actions = round_.legal_actions()
                if round_.game_phase == Phase.BIDDING and not rl_calls:
                    agent = heuristic_agent
                else:
                    agent = seating[seat]
                round_.step(agent.act(obs, legal_actions))
            points = round_.result()
            orientation_diffs.append(points[rl_team] - points[1 - rl_team])
        deal_diffs.append(np.mean(orientation_diffs))
    mean = np.mean(deal_diffs)
    se = np.std(deal_diffs, ddof=1) / np.sqrt(num_deals)
    return float(mean), float(se)
