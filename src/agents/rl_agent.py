import numpy as np
import torch

from model.encoding import encode
from model.networks import TarneebPolicyNet, masked_distribution, legal_mask
from tarneeb import game


class RLAgent:
    # sampling uses torch's random generator: torch.manual_seed(...) makes runs repeatable
    def __init__(self, policy: TarneebPolicyNet) -> None:
        self.policy = policy
        self.lstm_state = [None] * 4

    def act(self, observation: game.Observation, legal_actions: list[int]) -> int:
        return self.sample(observation, legal_actions)[0]

    @torch.no_grad()
    def sample(self, obs: game.Observation, legal_actions: list[int]) -> tuple[int, float, np.ndarray, np.ndarray]:
        # returns the sampled action, its log-probability, and the observation encoding and legal mask the policy saw
        # (as numpy arrays, so the rollout stores exactly the policy's input instead of building it again)
        device = next(self.policy.parameters()).device
        obs_encoding = encode(obs)
        mask = legal_mask(legal_actions, obs.phase)
        obs_tensor = torch.from_numpy(obs_encoding).to(device)
        offset = 0
        if obs.phase == game.Phase.BIDDING:
            offset = game.BID_ACTIONS.start
            logits = self.policy.call_logits(obs_tensor.unsqueeze(0))    # (1, NUM_CALLS)
        else:
            if len(obs.hand) == game.NUM_TRICKS:                    # the seat's first card of a new round: start from no memory
                self.lstm_state[obs.seat] = None
            logits, new_state = self.policy.playing_logits(obs_tensor.unsqueeze(0).unsqueeze(0), self.lstm_state[obs.seat])
            self.lstm_state[obs.seat] = new_state                   # logits: (1, 1, NUM_CARDS)

        dist = masked_distribution(logits.flatten(), torch.from_numpy(mask).to(device))
        index = dist.sample()
        log_prob = dist.log_prob(index)
        return index.item() + offset, log_prob.item(), obs_encoding, mask
