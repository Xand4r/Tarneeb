from tarneeb import game


class HumanAgent:
    def act(self, observation: game.Observation, legal_actions: list[int]) -> int:
        obs = observation
        hand = sorted(obs.hand, key=lambda a: (-game.action_to_card(a).suit, -game.action_to_card(a).rank))
        trump = obs.trump.name if obs.trump is not None else "-"
        print(f"\nseat {obs.seat} | {obs.phase.name} | trump {trump} | tricks won {obs.tricks_won} | score {obs.scores}")
        print("calls:", [[game.action_to_str(a) for a in c] for c in obs.calls])
        print("trick:", " ".join(game.action_to_str(a) for a in obs.curr_trick))
        print("hand: ", " ".join(game.action_to_str(a) for a in hand))
        for i, action in enumerate(legal_actions):
            print(f"{i:2}: {game.action_to_str(action)}")
        while True:
            choice = input("your move: ")
            if choice.isdigit() and int(choice) < len(legal_actions):
                return legal_actions[int(choice)]
            print("invalid choice, try again")
