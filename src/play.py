import random
from agents import HumanAgent, RandomAgent
from tarneeb.game import TarneebGame

if __name__ == "__main__":
    rng = random.Random()
    agents = [HumanAgent(), HumanAgent(), HumanAgent(), HumanAgent()]
    match = TarneebGame(goal=41, team_1_points=0, team_2_points=0, dealer=0, rng=rng)
    print("winning team:", match.play(agents))