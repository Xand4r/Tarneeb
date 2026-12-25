import random
import sys

from tarneeb import game, cards
from agents import heuristic_agent

# deals one round and lets the HeuristicAgent bid it, showing its top calls at every turn.
# Run: python src/show_heuristic.py [seed]   (the same seed gives the same deal and the same calls)

TOP_CALLS = 5
BAR_WIDTH = 30                  # characters for a probability of 100%
RED, BOLD, DIM, RESET = "\033[31m", "\033[1m", "\033[2m", "\033[0m"
SUIT_ORDER = (cards.Suit.SPADES, cards.Suit.HEARTS, cards.Suit.DIAMONDS, cards.Suit.CLUBS)
RED_SYMBOLS = ("♥", "♦")


def colored(text: str) -> str:
    # hearts and diamonds in red, also inside bids like 8♥
    return f"{RED}{text}{RESET}" if any(symbol in text for symbol in RED_SYMBOLS) else text


def hand_text(hand: tuple[int, ...]) -> str:
    # one block per suit, highest card first: ♠ A K 7 5   ♥ K 9 2 ...
    by_suit = {suit: [] for suit in cards.Suit}
    for card in map(game.action_to_card, sorted(hand, reverse=True)):
        by_suit[card.suit].append(cards.CARD_RANK_NAMES.get(card.rank, str(card.rank)))
    # pad before coloring: the invisible color codes would otherwise count as characters
    blocks = [colored(f"{cards.SYMBOLS[suit]} {' '.join(by_suit[suit]) or '-':<20}") for suit in SUIT_ORDER]
    return " ".join(blocks)


def situation(obs: game.Observation, legal_actions: list[int]) -> str:
    # what the heuristic is reacting to, in words
    if heuristic_agent.YES in legal_actions:
        return "partner asked about doubling"
    if heuristic_agent.QUADRUPLE in legal_actions:
        return "our bid was doubled"
    partner_bids = [call for call in obs.calls[(obs.seat + 2) % 4] if call in game.BID_ACTIONS]
    text = f"partner bid {game.action_to_str(partner_bids[-1])}" if partner_bids else "partner has not bid"
    if heuristic_agent.DOUBLE in legal_actions:
        text += ", opponents have the highest bid"
    return text


def show_deal(seed: int | None = None) -> None:
    if seed is None:
        seed = random.randrange(1_000_000)
    rng = random.Random(seed)
    deck = cards.Deck()
    deck.shuffle(rng)
    start_player = rng.randrange(4)
    round_ = game.TarneebRound(start_player, deck.deal())
    agent = heuristic_agent.HeuristicAgent(rng)

    print(f"{BOLD}seed {seed}{RESET} | start player {start_player} | dakeks {list(round_.dakeks) or 'none'}\n")
    for seat in range(4):
        obs = round_.observation(seat)
        tricks = agent._tricks_per_trump(obs)
        points = sum(max(game.action_to_card(action).rank - 10, 0) for action in obs.hand)
        dakek = f" {RED}DAKEK{RESET}" if seat in round_.dakeks else " " * 6
        print(f"{BOLD}seat {seat}{RESET} (team {seat % 2}){dakek}   {hand_text(obs.hand)}")
        estimates = "  ".join(colored(f"{game.TRUMP_SYMBOLS[trump]} {tricks[trump]:.1f}") for trump in game.Trumps)
        print(f"{DIM}    points {points:2}   tricks by trump: {RESET}{estimates}\n")

    print(f"{BOLD}bidding{RESET}")
    while round_.game_phase == game.Phase.BIDDING:
        seat = round_.current_player
        obs = round_.observation(seat)
        legal_actions = round_.legal_actions()
        probs = agent.call_probs(agent.call_scores(obs, legal_actions))
        action = rng.choices(legal_actions, weights=probs)[0]

        trust = f"trust {agent._trust(obs):.1f}"
        if heuristic_agent.DOUBLE in legal_actions:
            trust += f", defending {agent._trust(obs, defending=True):.1f}"
        called = colored(game.action_to_str(action))
        print(f"\n{BOLD}seat {seat} calls {called}{RESET}: {situation(obs, legal_actions)} {DIM}({trust}){RESET}")
        top = sorted(zip(legal_actions, probs), key=lambda pair: -pair[1])[:TOP_CALLS]
        for call, prob in top:
            marker = f"  {BOLD}<- called{RESET}" if call == action else ""
            bar = "█" * round(prob * BAR_WIDTH)
            print(f"    {colored(f'{game.action_to_str(call):<12}')} {prob:6.1%}  {bar}{marker}")
        if action not in [call for call, _ in top]:
            print(f"    {BOLD}called {colored(game.action_to_str(action))}{RESET} (not in the top {TOP_CALLS})")
        round_.step(action)

    if round_.highest_bid is None:
        print(f"\n{BOLD}nobody bid: reshuffle{RESET}")
    else:
        bidder = next(seat for seat in range(4) if round_.highest_bid in round_.calls[seat])
        multiplier = {1: "", 2: ", doubled", 4: ", quadrupled"}[round_.multiplier]
        print(f"\n{BOLD}contract: {colored(game.action_to_str(round_.highest_bid))} by seat {bidder}{multiplier}{RESET}")


if __name__ == "__main__":
    show_deal(int(sys.argv[1]) if len(sys.argv) > 1 else None)
