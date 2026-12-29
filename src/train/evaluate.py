import random
from collections.abc import Generator
from typing import NamedTuple

import numpy as np
import torch

from agents import HeuristicAgent
from model.networks import TarneebPolicyNet, masked_distribution
from tarneeb import game
from tarneeb.cards import Card, Deck
from tarneeb.game import Phase, TarneebRound
from train.rollout import Request, make_request, play_side_by_side


class Evaluation(NamedTuple):
    mean: float                     # the RL team's points minus the heuristic team's per round
    se: float                       # its standard error, over the deals
    changed_calls: float | None     # share of the network's calls that differ from the heuristic's; None: it made none


def _best_action(heuristic: HeuristicAgent, obs: game.Observation, legal_actions: list[int]) -> int:
    # the heuristic draws its calls at random; here it makes the one it rates highest, like the network
    if obs.phase == Phase.BIDDING:
        scores = heuristic.call_scores(obs, legal_actions)
        return legal_actions[scores.index(max(scores))]
    return heuristic.act(obs, legal_actions)


def _evaluation_round(start_player: int, hands: list[list[Card]], rl_team: int, heuristic: HeuristicAgent,
                      rl_calls: bool) -> Generator[Request, tuple[int, float], tuple[int, int, int]]:
    # one round, the network on the seats of rl_team; returns the RL team's points minus the heuristic team's,
    # the number of the network's calls and how many of them the heuristic would have made differently
    round_ = TarneebRound(start_player, hands)
    calls = changed = 0
    while not round_.is_over():
        obs = round_.observation(round_.current_player)
        legal_actions = round_.legal_actions()
        bidding = obs.phase == Phase.BIDDING
        if obs.seat % 2 != rl_team or (bidding and not rl_calls):
            action = _best_action(heuristic, obs, legal_actions)
        else:
            logit_index, _ = yield make_request(obs, legal_actions)
            action = logit_index + (game.BID_ACTIONS.start if bidding else 0)
            if bidding:
                calls += 1
                changed += action != _best_action(heuristic, obs, legal_actions)
        round_.step(action)
    points = round_.result()
    return points[rl_team] - points[1 - rl_team], calls, changed


def _network_round(start_player: int, hands: list[list[Card]]) -> Generator[Request, tuple[int, float], int]:
    # one round with networks on all four seats; returns team 0's points minus team 1's
    round_ = TarneebRound(start_player, hands)
    while not round_.is_over():
        obs = round_.observation(round_.current_player)
        logit_index, _ = yield make_request(obs, round_.legal_actions())
        round_.step(logit_index + (game.BID_ACTIONS.start if obs.phase == Phase.BIDDING else 0))
    points = round_.result()
    return points[0] - points[1]


def evaluation_against(policy: TarneebPolicyNet, opponent: TarneebPolicyNet, num_deals: int = 200,
                       seed: int = 43) -> tuple[float, float]:
    # like evaluation, but against another network (e.g. an older version of the policy), which also bids itself;
    # returns the mean and its standard error; exactly 0 against itself
    deal_rng = random.Random(seed)
    rounds = []
    for _ in range(num_deals):
        start_player = deal_rng.randrange(4)
        deck = Deck()
        deck.shuffle(deal_rng)
        hands = deck.deal()
        rounds += [_network_round(start_player, hands), _network_round(start_player, hands)]
    diffs = np.array(play_side_by_side(policy, rounds, best_moves=True, opponent=opponent)).reshape(num_deals, 2)
    deal_diffs = (diffs[:, 0] - diffs[:, 1]) / 2        # the policy is team 0 in the first round, team 1 in the second
    return float(deal_diffs.mean()), float(np.std(deal_diffs, ddof=1) / np.sqrt(num_deals))


def _bidding_situations(start_player: int, hands: list[list[Card]]
                        ) -> Generator[Request, tuple[int, float], list[Request]]:
    # the network bids one round on all four seats; returns every decision it had to make
    round_ = TarneebRound(start_player, hands)
    requests = []
    while round_.game_phase == Phase.BIDDING:
        requests.append(make_request(round_.observation(round_.current_player), round_.legal_actions()))
        logit_index, _ = yield requests[-1]
        round_.step(logit_index + game.BID_ACTIONS.start)
    return requests


class WordUsage:
    # how often a policy makes each word call, compared with an older version (the benchmark) in the same situations:
    # those that come up when the benchmark bids
    def __init__(self, benchmark: TarneebPolicyNet, num_deals: int = 2000, seed: int = 44) -> None:
        deal_rng = random.Random(seed)
        rounds = []
        for _ in range(num_deals):
            start_player = deal_rng.randrange(4)
            deck = Deck()
            deck.shuffle(deal_rng)
            rounds.append(_bidding_situations(start_player, deck.deal()))
        device = next(benchmark.parameters()).device
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):   # the training's stay untouched
            torch.manual_seed(seed)
            requests = [r for round_requests in play_side_by_side(benchmark, rounds) for r in round_requests]
        self.observations = torch.from_numpy(np.stack([r.observation for r in requests])).to(device)
        self.legal_masks = torch.from_numpy(np.stack([r.legal_mask for r in requests])).to(device)
        self.benchmark_shares = self._shares(benchmark)

    @torch.no_grad()
    def _shares(self, policy: TarneebPolicyNet) -> torch.Tensor:
        # the average probability of every call: its share of all calls, without the noise of drawing them
        return masked_distribution(policy.call_logits(self.observations), self.legal_masks).probs.mean(dim=0)

    def changes(self, policy: TarneebPolicyNet) -> dict[str, float]:
        # per word call: its share of all calls minus the benchmark's, in percentage points
        diffs = 100 * (self._shares(policy) - self.benchmark_shares)
        return {word.name: diffs[game.word_action(word) - game.BID_ACTIONS.start].item() for word in game.WordCall}


def evaluation(policy: TarneebPolicyNet, num_deals: int = 200, seed: int = 42, rl_calls: bool = False) -> Evaluation:
    # duplicate: every deal twice with the teams swapped; both sides always make their best move, nothing is drawn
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
    diffs, calls, changed = np.array(play_side_by_side(policy, rounds, best_moves=True)).T
    deal_diffs = diffs.reshape(num_deals, 2).mean(axis=1)
    se = np.std(deal_diffs, ddof=1) / np.sqrt(num_deals)
    return Evaluation(float(deal_diffs.mean()), float(se), float(changed.sum() / calls.sum()) if calls.sum() else None)
