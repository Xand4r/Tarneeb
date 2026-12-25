# one file per agent; every agent has an act(observation, legal_actions) -> int method
from .heuristic_agent import HeuristicAgent
from .human_agent import HumanAgent
from .random_agent import RandomAgent
from .rl_agent import RLAgent
