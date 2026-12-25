import os
import random
from pathlib import Path

import numpy as np

from model import encoding
from tarneeb import game, cards
from agents import heuristic_agent

# Generates the bidding data for pretraining: every bidding turn of every deal becomes one example
# (encoding -> the heuristic's blended call distribution). Saved in chunks of whole deals.
# Run from src/: python -m train.pretraining_data_generation

BLENDING = 0.025                # share of the uniform distribution over the legal calls, for drawing and for the target
DECISIONS_PER_CHUNK = 50_000    # about 290 MB in memory while collecting, 3.5 MB on disk
# a new folder for every encoding version and blending, so data made with other settings never mixes in
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / f"bidding_v{encoding.ENCODING_VERSION}_blend{BLENDING}"


def generate_call_data(rng: random.Random, agent: heuristic_agent.HeuristicAgent) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    # bids one deal; returns (feature, target, legal) for every bidding turn
    deck = cards.Deck()
    deck.shuffle(rng)
    start_player = rng.randrange(4)
    # random match score: the heuristic ignores it, so the network learns that it doesn't change the calls
    scores = (rng.randrange(-20, 41), rng.randrange(-20, 41))
    round_ = game.TarneebRound(start_player, deck.deal(), scores=scores)

    rows = []
    while round_.game_phase == game.Phase.BIDDING:
        seat = round_.current_player
        obs = round_.observation(seat)
        legal_actions = round_.legal_actions()
        probs = np.array(agent.call_probs(agent.call_scores(obs, legal_actions)))
        blended_probs = (1 - BLENDING) * probs + BLENDING / len(probs)
        # an index array keeps the order of legal_actions, which isn't always ascending (NOQUADRUPLE before QUADRUPLE)
        indices = np.array(legal_actions) - game.BID_ACTIONS.start
        legal = np.zeros(game.NUM_CALLS, dtype=bool)
        legal[indices] = True
        target = np.zeros(game.NUM_CALLS, dtype=np.float32)
        target[indices] = blended_probs
        rows.append((encoding.encode(obs), target, legal))

        action = rng.choices(legal_actions, weights=blended_probs)[0]
        round_.step(action)
    return rows


def main(num_chunks: int, seed: int = 0) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for chunk in range(num_chunks):
        path = DATA_DIR / f"chunk_{chunk:04d}.npz"
        if path.exists():                       # made by an earlier run: continue after it
            continue
        rng = random.Random(seed * 1_000_000 + chunk)   # one seed per chunk: every chunk can be made again on its own
        agent = heuristic_agent.HeuristicAgent(rng)
        rows = []
        while len(rows) < DECISIONS_PER_CHUNK:  # checked after each deal, so a chunk only holds whole deals
            rows += generate_call_data(rng, agent)
        features, targets, legal = map(np.stack, zip(*rows))

        # write to a temporary file first, so an interrupted run never leaves a half-written chunk behind
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, feature=features, target=targets, legal=legal,
                                blending=BLENDING, encoding_version=encoding.ENCODING_VERSION)
        os.replace(tmp, path)
        print(f"{path.name}: {len(rows)} decisions")


if __name__ == "__main__":
    main(num_chunks=40)
