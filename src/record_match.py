import json
import random
import sys
from datetime import datetime
from pathlib import Path

import torch

from agents import HumanAgent, RLAgent
from model.encoding import encode
from model.networks import TarneebPolicyNet, legal_mask, masked_distribution
from tarneeb import cards, game

# plays a match like play.py, you against the final bot (your partner and both opponents),
# and records every round: all four hands, every call and card, and for every bot move the whole distribution
# it drew that move from (the bot samples from it, it does not always take the most likely move).
# Run from src/:  python record_match.py [your seat 0-3] [seed]
# Writes recordings/match_<time>.json (for scripts) and .txt (to read) in the project folder.

ROOT = Path(__file__).resolve().parent.parent
BOT_PATH = ROOT / "results" / "tarneeb_bot.pt"
RECORDINGS = ROOT / "recordings"
GOAL = 41
BAR_WIDTH = 40                  # characters for a probability of 100% in the .txt
MIN_SHOWN = 0.005               # moves below this probability are only counted in the .txt, not drawn ...
SHOW_ALL_UP_TO = 6              # ... unless there are at most this many legal moves: then every one is shown
BLOCKS = " ▏▎▍▌▋▊▉█"            # eighths of a character, for smooth bars


def load_bot() -> RLAgent:
    checkpoint = torch.load(BOT_PATH, map_location="cpu")
    policy = TarneebPolicyNet(**checkpoint["config"])
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return RLAgent(policy)


@torch.no_grad()
def bot_probs(bot: RLAgent, obs: game.Observation, legal_actions: list[int], advance: bool = False) -> list[tuple[str, float]]:
    # the distribution the bot is about to sample from, every legal move, most likely first;
    # call before bot.act, which moves the LSTM state on. For the human's seat pass advance=True:
    # bot.act never runs there, so this keeps the bot's memory of that seat's tricks going instead
    x = torch.from_numpy(encode(obs))
    mask = torch.from_numpy(legal_mask(legal_actions, obs.phase))
    offset = 0
    if obs.phase == game.Phase.BIDDING:
        offset = game.BID_ACTIONS.start
        logits = bot.policy.call_logits(x.unsqueeze(0))
    else:
        state = None if len(obs.hand) == game.NUM_TRICKS else bot.lstm_state[obs.seat]
        logits, new_state = bot.policy.playing_logits(x.unsqueeze(0).unsqueeze(0), state)
        if advance:
            bot.lstm_state[obs.seat] = new_state
    probs = masked_distribution(logits.flatten(), mask).probs.tolist()
    dist = [(game.action_to_str(action).strip(), round(probs[action - offset], 4)) for action in legal_actions]
    return sorted(dist, key=lambda pair: -pair[1])


def bar(prob: float) -> str:
    eighths = round(prob * BAR_WIDTH * 8)
    return "█" * (eighths // 8) + (BLOCKS[eighths % 8] if eighths % 8 else "")


def distribution_lines(dist: list[tuple[str, float]], drawn: str, label: str = "drawn") -> list[str]:
    lines = []
    show_all = len(dist) <= SHOW_ALL_UP_TO
    for action, prob in dist:
        if show_all or prob >= MIN_SHOWN or action == drawn:
            marker = f"  <- {label}" if action == drawn else ""
            lines.append(f"        {action:<12} {prob:6.1%}  {bar(prob)}{marker}")
    hidden = 0 if show_all else sum(1 for action, prob in dist if prob < MIN_SHOWN and action != drawn)
    if hidden:
        lines.append(f"        {hidden} other legal move{'s' * (hidden > 1)} below {MIN_SHOWN:.1%}")
    return lines


def seat_name(seat: int, human_seat: int) -> str:
    # "seat 2", with (you) or (teammate) for your side of the table
    if seat == human_seat:
        return f"seat {seat} (you)"
    if seat == (human_seat + 2) % 4:
        return f"seat {seat} (teammate)"
    return f"seat {seat}"


def card_str(card: cards.Card) -> str:
    return str(card).strip()


def play_round(round_: game.TarneebRound, human_seat: int, human: HumanAgent, bot: RLAgent) -> list[dict]:
    moves = []
    while not round_.is_over():
        seat = round_.current_player
        obs = round_.observation(seat)
        legal_actions = round_.legal_actions()
        move = {"seat": seat, "phase": obs.phase.name}
        if seat == human_seat:
            move["bot_probs"] = bot_probs(bot, obs, legal_actions, advance=True)  # what the bot would do in your seat
            action = human.act(obs, legal_actions)
        else:
            move["bot_probs"] = bot_probs(bot, obs, legal_actions)
            action = bot.act(obs, legal_actions)
        move["action"] = game.action_to_str(action).strip()
        if obs.phase == game.Phase.PLAYING and len(round_.curr_trick) == 3:
            round_.step(action)
            move["trick_won_by"] = round_.trick_leader
            # the HumanAgent only shows the trick in progress, so show each finished trick as soon as it ends
            played = [f"{seat_name((obs.trick_leader + i) % 4, human_seat)} {game.action_to_str(card).strip()}"
                      for i, card in enumerate(obs.curr_trick + (action,))]
            print(f"\ntrick finished: {', '.join(played)} -> {seat_name(round_.trick_leader, human_seat)}")
        else:
            round_.step(action)
        moves.append(move)
    return moves


def play_match(human_seat: int, seed: int, path: Path) -> dict:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    human, bot = HumanAgent(), load_bot()
    scores, dealer = [0, 0], 0
    record = {"seed": seed, "human_seat": human_seat, "goal": GOAL, "rounds": []}

    # the same loop as TarneebGame.play, with the round kept so it can be recorded
    while scores[0] < GOAL and scores[1] < GOAL:
        start_player = (dealer + 1) % 4
        deck = cards.Deck()
        deck.shuffle(rng)
        hands = deck.deal()
        round_ = game.TarneebRound(start_player, hands, scores=tuple(scores))
        entry = {
            "start_player": start_player,
            "scores_before": list(scores),
            "hands": [[card_str(c) for c in sorted(h, key=lambda c: (-c.suit, -c.rank))] for h in hands],
            "dakeks": list(round_.dakeks),
        }
        name = lambda seat: seat_name(seat, human_seat)
        print(f"\n{'=' * 70}\nround {len(record['rounds']) + 1} | start player: {name(start_player)}"
              f" | score {scores}")
        if round_.dakeks:               # with a dakek the bidding doesn't begin at the start player
            first = round_.current_player
            print(f"dakek at {name(round_.dakeks[0])}: {name(first)} calls first")
        entry["moves"] = play_round(round_, human_seat, human, bot)

        if round_.highest_bid is None:      # no bid -> redeal with the same dealer
            entry["result"] = None
            print("\nnobody bid: redeal")
        else:
            dealer = start_player
            result = round_.result()
            scores[0] += result[0]
            scores[1] += result[1]
            entry["contract"] = game.action_to_str(round_.highest_bid)
            entry["multiplier"] = round_.multiplier
            entry["tricks_won"] = [len(w) // 4 for w in round_.won_tricks]
            entry["result"] = list(result)
            print(f"\nround over: contract {entry['contract']} x{round_.multiplier}, tricks per seat {entry['tricks_won']}, "
                  f"points {result}, score {scores}")
        record["rounds"].append(entry)
        save(record, path)              # after every round, so quitting mid-match keeps what was played

    record["final_scores"] = scores
    record["winning_team"] = 0 if scores[0] > scores[1] else 1
    save(record, path)
    return record


def save(record: dict, path: Path) -> None:
    RECORDINGS.mkdir(exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    path.with_suffix(".txt").write_text(to_text(record))


def to_text(record: dict) -> str:
    human = record["human_seat"]
    name = lambda seat: seat_name(seat, human)
    lines = [f"seed {record['seed']} | you: seat {human}, team {human % 2} | goal {record['goal']}"]
    for number, entry in enumerate(record["rounds"], 1):
        lines += ["", "=" * 70, f"round {number} | start player {entry['start_player']} | score before {entry['scores_before']}"
                  f" | dakeks {entry['dakeks'] or 'none'}"]
        for seat, hand in enumerate(entry["hands"]):
            lines.append(f"  {name(seat):<18} {' '.join(hand)}")
        phase = None
        for move in entry["moves"]:
            if move["phase"] != phase:
                phase = move["phase"]
                lines.append(f"\n  {phase.lower()}")
            dist = move["bot_probs"]
            prob = dict(dist)[move["action"]]
            if move["seat"] == human:
                note = "the bot's favourite too" if move["action"] == dist[0][0] else f"the bot would play {dist[0][0]} {dist[0][1]:.0%}"
                lines.append(f"    {name(move['seat']):<18} {move['action']:<12} bot gives it {prob:.0%}, {note}")
                lines += distribution_lines(dist, move["action"], "you")
            else:
                note = "the most likely move" if move["action"] == dist[0][0] else f"most likely was {dist[0][0]} {dist[0][1]:.0%}"
                lines.append(f"    {name(move['seat']):<18} {move['action']:<12} drawn with {prob:.0%}, {note}")
                lines += distribution_lines(dist, move["action"])
            if "trick_won_by" in move:
                lines.append(f"    -> trick to {name(move['trick_won_by'])}")
        if entry["result"] is None:
            lines.append("\n  nobody bid: redeal")
        else:
            lines.append(f"\n  contract {entry['contract']} x{entry['multiplier']} | tricks per seat {entry['tricks_won']}"
                         f" | points {entry['result']}")
    if "final_scores" in record:
        lines += ["", f"final score {record['final_scores']}, team {record['winning_team']} wins"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    human_seat = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else random.randrange(1_000_000)
    path = RECORDINGS / f"match_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    record = play_match(human_seat, seed, path)
    print(f"\nteam {record['winning_team']} wins, recorded in {path}.json and .txt")
