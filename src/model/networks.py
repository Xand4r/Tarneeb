import torch
import numpy as np
from model.encoding import ACTOR_ENCODING_SIZE, CRITIC_ENCODING_SIZE
from tarneeb import game



def init_backbone(input_size, hidden_size = 512):
    # policy: input_size = ACTOR_ENCODING_SIZE; value net: CRITIC_ENCODING_SIZE (its encoding adds the hidden cards)
    backbone = torch.nn.Sequential(
        torch.nn.Linear(input_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, hidden_size),
        torch.nn.ReLU(),
    )
    return backbone

def init_policy_calling_head(input_size = 512, hidden_size = 512):
    # input_size must equal the backbone's hidden_size
    head = torch.nn.Sequential(
        torch.nn.Linear(input_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, game.NUM_CALLS)
    )
    return head

def init_policy_playing_head(input_size = 512, lstm_size = 256, hidden_size = 256):
    # input_size must equal the backbone's hidden_size
    return PolicyPlayingHead(input_size, lstm_size, hidden_size)

def init_value_head(input_size = 512, hidden_size = 512):
    head = torch.nn.Sequential(
        torch.nn.Linear(input_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, 1)
    )
    return head

class PolicyPlayingHead(torch.nn.Module):
    def __init__(self, input_size, lstm_size, hidden_size):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=lstm_size, batch_first=True)
        # reads the current turn (x) and the memory of the round (LSTM output) side by side
        self.out = torch.nn.Sequential(
            torch.nn.Linear(input_size + lstm_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, game.NUM_CARDS)
        )

    def forward(self, x, state=None):
        # x: (batch, turns, input_size); one turn while playing, all 13 of a round in training
        # state: (h, c) returned by the previous call, or None at the start of a round (zeros)
        memory, state = self.lstm(x, state)
        logits = self.out(torch.cat([x, memory], dim=-1))     # (batch, turns, NUM_CARDS)
        return logits, state

class TarneebPolicyNet(torch.nn.Module):
    def __init__(self, hidden_size = 512, calling_hidden_size = 512, lstm_size = 256, playing_hidden_size = 256):
        super().__init__()

        self.backbone = init_backbone(ACTOR_ENCODING_SIZE, hidden_size)

        self.calling_head = init_policy_calling_head(hidden_size, calling_hidden_size)

        self.playing_head = init_policy_playing_head(hidden_size, lstm_size, playing_hidden_size)

    def call_logits(self, x):
        # x: (batch, ACTOR_ENCODING_SIZE) -> (batch, NUM_CALLS)
        features = self.backbone(x)
        return self.calling_head(features)

    def playing_logits(self, x, lstm_state = None):
        # x: (batch, turns, ACTOR_ENCODING_SIZE) -> (batch, turns, NUM_CARDS), plus the LSTM state for the seat's next turn
        # lstm_state: None at the seat's first play turn of a round
        features = self.backbone(x)
        logits, lstm_state = self.playing_head(features, lstm_state)
        return logits, lstm_state

class TarneebValueNet(torch.nn.Module):
    def __init__(self, hidden_size = 512):
        super().__init__()

        self.backbone = init_backbone(CRITIC_ENCODING_SIZE, hidden_size)
        self.head = init_value_head(hidden_size, hidden_size)

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features).squeeze(-1)


def masked_distribution(logits, legal):
    # legal: bool tensor with the same shape as logits, True where the move is allowed
    # -1e9 instead of -inf: illegal moves get probability 0 without nan in log_prob or entropy
    legal_logits = logits.masked_fill(~legal, -1e9)
    return torch.distributions.Categorical(logits=legal_logits)

def legal_mask(legal_actions: list[int], phase: game.Phase) -> np.ndarray:
    offset = 0
    if phase == game.Phase.BIDDING:
        offset = game.BID_ACTIONS.start  # logit index = action - 52
        legal = np.zeros(game.NUM_CALLS, dtype=np.bool)
    else:
        legal = np.zeros(game.NUM_CARDS, dtype=np.bool)
    legal[[action - offset for action in legal_actions]] = True
    return legal