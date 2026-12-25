import random


class RandomAgent:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def act(self, observation, legal_actions: list[int]) -> int:
        return self.rng.choice(legal_actions)
