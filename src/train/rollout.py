import random
from collections.abc import Generator
from typing import Any, NamedTuple

import numpy as np
import torch

from agents import HeuristicAgent, RLAgent
from model.encoding import ACTOR_ENCODING_SIZE, CRITIC_ENCODING_SIZE, encode, encode_critic
from model.networks import TarneebPolicyNet, legal_mask, masked_distribution
from tarneeb import cards, game
from tarneeb.game import Phase, TarneebRound
from train.pretraining_data_generation import BLENDING


class Decisions(NamedTuple):
    # one seat's decisions of one phase in one round, in order
    observations: np.ndarray    # (n, ACTOR_ENCODING_SIZE)
    states: np.ndarray          # (n, CRITIC_ENCODING_SIZE)
    legal_masks: np.ndarray     # (n, NUM_CALLS or NUM_CARDS)
    actions: np.ndarray         # (n,) logit index: calls action - 52, plays the card action
    log_probs: np.ndarray       # (n,)
    anchor_probs: np.ndarray    # calls: (n, NUM_CALLS) the blended heuristic's distribution, the KL anchor; plays: (n, 0)


class SeatRound(NamedTuple):
    calls: Decisions        # 0 rows when bid_agent did the bidding
    plays: Decisions        # 13 rows, 0 after a redeal
    reward: float           # (own team - other team) / 13


class Request(NamedTuple):
    # a decision that a round is waiting for; the answer is (logit index, log-probability)
    phase: Phase
    seat: int
    first_card: bool            # the seat's first card of the round: its LSTM starts from no memory
    observation: np.ndarray     # (ACTOR_ENCODING_SIZE,)
    legal_mask: np.ndarray      # (NUM_CALLS or NUM_CARDS,)


def make_request(obs: game.Observation, legal_actions: list[int]) -> Request:
    first_card = obs.phase == Phase.PLAYING and len(obs.hand) == game.NUM_TRICKS
    return Request(obs.phase, obs.seat, first_card, encode(obs), legal_mask(legal_actions, obs.phase))


NO_ANCHOR = np.zeros(0, np.float32)     # plays have no anchor


def _to_decisions(records: list[tuple], num_outputs: int, anchor_width: int) -> Decisions:
    if not records:
        return Decisions(np.zeros((0, ACTOR_ENCODING_SIZE), np.float32), np.zeros((0, CRITIC_ENCODING_SIZE), np.float32),
                         np.zeros((0, num_outputs), bool), np.zeros(0, np.int64), np.zeros(0, np.float32),
                         np.zeros((0, anchor_width), np.float32))
    observations, states, legal_masks, actions, log_probs, anchor_probs = zip(*records)
    return Decisions(np.stack(observations), np.stack(states), np.stack(legal_masks),
                     np.array(actions, dtype=np.int64), np.array(log_probs, dtype=np.float32), np.stack(anchor_probs))


def _heuristic_anchor(heuristic: HeuristicAgent, obs: game.Observation, legal_actions: list[int]) -> np.ndarray:
    # the heuristic's call distribution, blended with the uniform one exactly like the BC targets
    probs = np.array(heuristic.call_probs(heuristic.call_scores(obs, legal_actions)))
    anchor = np.zeros(game.NUM_CALLS, np.float32)
    anchor[np.array(legal_actions) - game.BID_ACTIONS.start] = (1 - BLENDING) * probs + BLENDING / len(probs)
    return anchor


def play_round(rng: random.Random, bid_agent: game.Agent | None = None
               ) -> Generator[Request, tuple[int, float], list[SeatRound]]:
    # a generator: pauses at every decision of the network, so collect_batch can answer many rounds at once
    # bid_agent bids instead of the network, unrecorded; returns [] if its bidding ended in a redeal
    deck = cards.Deck()
    deck.shuffle(rng)
    round_ = TarneebRound(rng.randrange(4), deck.deal())
    records = {Phase.BIDDING: [[] for _ in range(4)], Phase.PLAYING: [[] for _ in range(4)]}
    heuristic = HeuristicAgent(rng)     # only for the anchor: computing its distribution draws no random numbers

    while not round_.is_over():
        seat = round_.current_player
        phase = round_.game_phase
        obs = round_.observation(seat)
        legal_actions = round_.legal_actions()
        if phase == Phase.BIDDING and bid_agent is not None:
            action = bid_agent.act(obs, legal_actions)
        else:
            request = make_request(obs, legal_actions)
            logit_index, log_prob = yield request
            obs_encoding, mask = request.observation, request.legal_mask
            state_encoding = encode_critic(obs, round_.hands, round_.played, obs_encoding)
            if phase == Phase.BIDDING:
                action = logit_index + game.BID_ACTIONS.start
                anchor_probs = _heuristic_anchor(heuristic, obs, legal_actions)
            else:
                action = logit_index
                anchor_probs = NO_ANCHOR
            records[phase][seat].append((obs_encoding, state_encoding, mask, logit_index, log_prob, anchor_probs))
        round_.step(action)

    if round_.highest_bid is None and bid_agent is not None:
        return []
    points = round_.result()
    return [SeatRound(calls=_to_decisions(records[Phase.BIDDING][seat], game.NUM_CALLS, game.NUM_CALLS),
                      plays=_to_decisions(records[Phase.PLAYING][seat], game.NUM_CARDS, 0),
                      reward=(points[seat % 2] - points[1 - seat % 2]) / game.NUM_TRICKS)
            for seat in range(4)]


def _play_counted_round(rng: random.Random, bid_agent: game.Agent | None
                        ) -> Generator[Request, tuple[int, float], list[SeatRound]]:
    # deals again until a round doesn't end in a redeal of bid_agent
    while True:
        round_data = yield from play_round(rng, bid_agent)
        if round_data:
            return round_data


class _BatchedPolicy:
    # answers the waiting decisions of many rounds with one forward pass per phase
    def __init__(self, policy: TarneebPolicyNet, num_rounds: int, best_moves: bool = False) -> None:
        self.policy = policy
        self.best_moves = best_moves    # True: always the most likely move instead of drawing one
        self.device = next(policy.parameters()).device
        # the LSTM memory of every seat in every round
        self.h = torch.zeros(num_rounds, 4, policy.playing_head.lstm.hidden_size, device=self.device)
        self.c = torch.zeros_like(self.h)

    def answer(self, requests: dict[int, Request]) -> dict[int, tuple[int, float]]:
        # requests and answers by round number
        answers = {}
        for phase in (Phase.BIDDING, Phase.PLAYING):
            rounds = [i for i, request in requests.items() if request.phase == phase]
            if not rounds:
                continue
            waiting = [requests[i] for i in rounds]
            observations = torch.from_numpy(np.stack([r.observation for r in waiting])).to(self.device)
            masks = torch.from_numpy(np.stack([r.legal_mask for r in waiting])).to(self.device)
            if phase == Phase.BIDDING:
                logits = self.policy.call_logits(observations)
            else:
                logits = self._playing_logits(observations, rounds, waiting)
            dist = masked_distribution(logits, masks)
            indices = dist.probs.argmax(dim=-1) if self.best_moves else dist.sample()
            log_probs = dist.log_prob(indices)
            answers.update(zip(rounds, zip(indices.tolist(), log_probs.tolist())))
        return answers

    def _playing_logits(self, observations: torch.Tensor, rounds: list[int], waiting: list[Request]) -> torch.Tensor:
        round_idx = torch.tensor(rounds, device=self.device)
        seat_idx = torch.tensor([r.seat for r in waiting], device=self.device)
        first_card = torch.tensor([r.first_card for r in waiting], device=self.device).unsqueeze(1)
        h = self.h[round_idx, seat_idx].masked_fill(first_card, 0.0)
        c = self.c[round_idx, seat_idx].masked_fill(first_card, 0.0)
        logits, (h, c) = self.policy.playing_logits(observations.unsqueeze(1), (h.unsqueeze(0), c.unsqueeze(0)))
        self.h[round_idx, seat_idx] = h.squeeze(0)
        self.c[round_idx, seat_idx] = c.squeeze(0)
        return logits.squeeze(1)        # one turn per round: (B, 1, NUM_CARDS) -> (B, NUM_CARDS)


class _TwoPolicies:
    # two networks against each other: in round i, policy plays the seats of team i % 2 and opponent the others
    def __init__(self, policy: TarneebPolicyNet, opponent: TarneebPolicyNet, num_rounds: int, best_moves: bool) -> None:
        self.sides = [_BatchedPolicy(p, num_rounds, best_moves) for p in (policy, opponent)]

    def answer(self, requests: dict[int, Request]) -> dict[int, tuple[int, float]]:
        answers = {}
        for side, batched_policy in enumerate(self.sides):
            answers.update(batched_policy.answer({i: request for i, request in requests.items()
                                                  if (request.seat + i) % 2 == side}))
        return answers


@torch.no_grad()
def play_side_by_side(policy: TarneebPolicyNet, rounds: list[Generator[Request, tuple[int, float], Any]],
                      best_moves: bool = False, opponent: TarneebPolicyNet | None = None) -> list[Any]:
    # runs all rounds to their end and returns their results, in order: the network answers one decision of every
    # round at a time, on the policy's device; best_moves: see _BatchedPolicy
    # opponent: a second network that plays against policy, see _TwoPolicies
    if opponent is None:
        batched_policy = _BatchedPolicy(policy, len(rounds), best_moves)
    else:
        batched_policy = _TwoPolicies(policy, opponent, len(rounds), best_moves)
    results: list[Any] = [None] * len(rounds)
    answers: dict[int, tuple[int, float] | None] = dict.fromkeys(range(len(rounds)))    # None starts a generator
    while answers:
        requests = {}
        for i, answer in answers.items():
            try:
                requests[i] = rounds[i].send(answer)
            except StopIteration as stop:       # the round is over: its return value comes with the exception
                results[i] = stop.value
        answers = batched_policy.answer(requests)
    return results


def collect_batch(agent: RLAgent, rng: random.Random, num_rounds: int,
                  bid_agent: game.Agent | None = None) -> list[SeatRound]:
    rounds = [_play_counted_round(random.Random(rng.random()), bid_agent) for _ in range(num_rounds)]
    return [seat_round for round_data in play_side_by_side(agent.policy, rounds) for seat_round in round_data]


class PhaseBatch(NamedTuple):
    # the Decisions of a whole batch plus their GAE results; calls: (N, ...), plays: (B, 13, ...)
    observations: torch.Tensor
    states: torch.Tensor
    legal_masks: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    anchor_probs: torch.Tensor
    advantages: torch.Tensor        # normalized
    returns: torch.Tensor


class Batch(NamedTuple):
    calls: PhaseBatch
    plays: PhaseBatch


def _phase_batch(rows: list[tuple[np.ndarray, ...]], combine) -> PhaseBatch:
    # rows: one tuple of fields per seat-round; combine: np.concatenate for calls, np.stack for plays
    return PhaseBatch(*(torch.from_numpy(combine(field)) for field in zip(*rows)))


def to_tensors(seat_rounds: list[SeatRound], advantages: list[np.ndarray], returns: list[np.ndarray]) -> Batch:
    calls, plays = [], []
    for r, adv, ret in zip(seat_rounds, advantages, returns):
        num_calls = len(r.calls.actions)
        calls.append((*r.calls, adv[:num_calls], ret[:num_calls]))
        if len(r.plays.actions):
            plays.append((*r.plays, adv[num_calls:], ret[num_calls:]))
    return Batch(calls=_phase_batch(calls, np.concatenate), plays=_phase_batch(plays, np.stack))
