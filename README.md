# Tarneeb

A Python engine for Tarneeb, a four-player trick-taking card game, played with the house rules described below. The engine is built so it can later be used to train agents through self-play reinforcement learning.

## Running

```
python src/play.py
```

This starts a match to 41 points with four human players taking turns in the terminal. The `agents` folder also contains a `RandomAgent` and a rule-based `HeuristicAgent` (it scores every call when bidding and plays cards by a few simple rules).

```
python src/show_heuristic.py [seed]
```

This deals one round, shows all four hands with their estimated tricks per trump, and lets the `HeuristicAgent` bid it. At every turn it shows the top 5 calls with their probabilities and which one was called. The same seed gives the same deal and the same calls.

The training scripts import from several packages, so run them from `src/` as modules:

```
cd src
python -m train.pretraining_data_generation
python -m train.pretrain_bidding
python -m train.train_ppo
python -m train.benchmark
```

`train.train_ppo` is set up as the last of three long runs and continues from the local checkpoints of the earlier ones in `models/`, which are not in the repository. To train from scratch, call its `main` with a new `run_name`, `start_from` set to the checkpoint that `pretrain_bidding` saved, and `switch_at` set to the iteration from which the bot should bid itself. The final bot and the statistics of the whole training are in [results/](results/README.md).

In PyCharm the run button works directly, because `src` is marked as Sources Root.

Requires Python 3.10+. `model/encoding.py` needs NumPy; the network and `pretrain_bidding.py` need PyTorch, and its loss plot and the progress window of `train_ppo.py` need matplotlib.

## Project structure

| Path | Contents |
|---|---|
| `src/tarneeb/cards.py` | `Card`, `Suit`, `Deck` |
| `src/tarneeb/game.py` | Action encoding, `Observation`, `TarneebRound` (one deal), `TarneebGame` (a full match) |
| `src/agents/` | one file per agent: `human_agent.py`, `random_agent.py`, `heuristic_agent.py` (`HeuristicAgent` and its scoring values), `rl_agent.py` (`RLAgent`, the network as a player) |
| `src/model/encoding.py` | Turns an `Observation` into a fixed-size vector for a neural network; `encode_critic()` adds the hidden hands and played cards for the value network; `describe()` shows an encoding in words |
| `src/model/networks.py` | `TarneebPolicyNet` (calling and playing heads) and `TarneebValueNet` (critic) |
| `src/train/` | `pretraining_data_generation.py` (bidding dataset from the `HeuristicAgent`), `pretrain_bidding.py` (behaviour cloning), `rollout.py` (self-play data), `ppo.py` (GAE and the PPO update), `evaluate.py` (duplicate deals against the `HeuristicAgent` or an older version, and how the use of the word calls changed), `train_ppo.py` (the training loop), `progress_plot.py` (its live progress window, also saved as `models/<run_name>/progress.png`), `benchmark.py` (how fast a machine trains) |
| `src/play.py` | Entry point: a match in the terminal |
| `src/show_heuristic.py` | Shows how the `HeuristicAgent` bids one deal |
| `docs/encoding.md` | Layout of the encoding and why it looks like this |
| `docs/benchmark_<system>.md` | Training speed of a machine, written by `train/benchmark.py` |
| `results/` | The final bot, the training statistics as one CSV file, and what its columns mean |
| `data/`, `models/` | Generated datasets and saved checkpoints (not in the repository) |

## Rules

### Players and cards

- Four players in two fixed partnerships. Partners sit opposite each other: seats 0 and 2 play against seats 1 and 3.
- A standard 52-card deck, 13 cards per player. Ace is high, 2 is low.
- Turns go around the table in seat order (0 → 1 → 2 → 3 → 0). The exceptions are the first lap of the bidding after a dakek, asking for a double, and answering a double (see below).

### Dealer

- The player after the dealer is the start player. Without a dakek, they make the first call.
- After every round that is played out, the dealer passes to the next seat. After a reshuffle (see below) the same dealer deals again.

### Dakek

A dakek is a hand with fewer than 4 high-card points, counting A = 4, K = 3, Q = 2, J = 1.

If a player holds a dakek:

- The minimum bid becomes 10 Sans.
- The calling order changes: first the opponent after the dakek player, then the other opponent, then the dakek player's partner, and the dakek player calls last.
- This order only lasts until the first bid is made. After that, turns follow the normal seat order from the bidder. For example, if the first opponent bids immediately, the dakek player's partner calls next.
- If several players hold a dakek, all of them are known at the table, but only the first one counting from the player after the dealer changes the rules.

### Bidding

- A bid is a number of tricks (7–13) plus a strain. Strains from low to high: ♣ Clubs, ♦ Diamonds, ♥ Hearts, ♠ Spades, Sans (no trump).
- Bids are ranked by number first, then strain: 7♣ < 7♦ < … < 7 Sans < 8♣ < … < 13 Sans. A new bid must be higher than the current highest bid.
- On every turn a player makes one call: either a higher bid or a word call.
- The normal word calls are JUSTDAKEK, HELPER, PASS, JUSTINHELPER and JUSTINPASS. They have no effect on the rules; they are signals to the table. A player who made a word call may still bid on a later turn.
- The other word calls (ASKDOUBLE, YES, NO, DOUBLE, QUADRUPLE and NOQUADRUPLE) are explained under Double and Quadruple.
- After a bid, the other three players each get one turn, unless one of them bids higher or doubles. If all three make a normal word call, the bidding ends. The player with the highest bid does not get another turn to raise it.
- When the bidding ends, the highest bid becomes the contract and its strain becomes trump.
- If nobody bids during the first lap of four calls, the cards are reshuffled and the same dealer deals again. Nobody scores.

### Double and Quadruple

- On their turn, a player can call DOUBLE if the other team has the highest bid. Any bid can be doubled, including Sans.
- Instead of deciding right away, they can first call ASKDOUBLE. Their partner answers YES or NO, and then the asker makes their call. They don't have to follow the answer, but they can't ask again. Asking for a Quadruple is not possible.
- Asks and answers are heard by everyone. They don't count towards the end of the bidding.
- After a DOUBLE no more bids can be made. The bidding team can answer, one player after the other: first the player after the doubler, then that player's partner. The doubler's partner gets no turn.
- Each of them calls QUADRUPLE or NOQUADRUPLE. Bidding ends with a QUADRUPLE or with the second NOQUADRUPLE.
- Double multiplies the bidding team's points by 2, Quadruple by 4 (see Scoring).

### Play

- The player who made the winning bid leads the first trick.
- Players must follow the led suit if they can. Otherwise they may play any card; there is no obligation to trump.
- A trick is won by the highest trump played, or, if no trump was played, by the highest card of the led suit. In a Sans contract there is no trump.
- The winner of a trick leads the next one. A round has 13 tricks.

### What every player can see

- Their own hand
- Which players hold a dakek
- Every call made during bidding, who made it and in which order, including asks and answers
- The highest bid, whether it was doubled or quadrupled, and trump
- The cards in the current trick
- The last completed trick
- How many tricks each player has won
- The match score

Older tricks can't be looked at again. Players may remember them, but the engine does not show them.

### Scoring

- If the bidding team wins at least as many tricks as it bid, it scores the number of tricks it won. The defenders score nothing.
- Kaboot: if the bidding team wins all 13 tricks, it scores 26 points if it bid 13, and 16 points for any lower bid. If the defenders win all 13 tricks, it is not a kaboot: they score their 13 tricks as usual.
- If the bidding team falls short, it loses the number it bid, and the defenders score the tricks they won.
- After a Double, the bidding team's points count 2x, and after a Quadruple 4x, whether it makes the contract or not. This includes a kaboot. The defenders' points are never multiplied.
- The first team to reach the match goal wins. The goal is agreed before the match; the basic game is played to 41 points.

Examples: a team bids 8 and wins 9 tricks, so it scores +9. A team bids 8 and wins only 6 tricks, so it scores −8 and the defenders score +7. With a Double, the first result becomes +18 and the second one −16, while the defenders still score +7. A team that bids 8 and wins all 13 tricks scores +16 (+32 with a Double); one that bids 13 and wins all 13 scores +26.

## Engine

### Action space

Every move in the game is a single integer:

| Actions | Meaning | Formula |
|---|---|---|
| 0–51 | Play a card | `(rank - 2) * 4 + suit` |
| 52–86 | Bid | `52 + (count - 7) * 5 + strain` |
| 87–97 | Word call | `87 + call` |

The word calls in order are JUSTDAKEK 87, HELPER 88, PASS 89, JUSTINHELPER 90, JUSTINPASS 91, ASKDOUBLE 92, DOUBLE 93, QUADRUPLE 94, NOQUADRUPLE 95, YES 96 and NO 97.

Suits are numbered Clubs 0, Diamonds 1, Hearts 2, Spades 3, and strains add Sans 4. Bids are numbered in rank order, so a higher bid is always a larger action number.

### Agents

An agent is any object with an `act(observation, legal_actions) -> int` method, such as a random bot, a human at the terminal or a neural network. `TarneebGame.play(agents)` asks `agents[seat]` for that seat's moves. The `Observation` an agent receives contains its own hand plus the public information at the table, so no player can see another player's cards. Seats in it are absolute (0–3), and cards and calls are action numbers. The calls are there twice: per seat in `calls`, and as `(seat, call)` pairs in the order they were made in `call_history`.

`legal_actions` already contains only the moves the rules allow at that moment, for example only YES and NO after an ASKDOUBLE.

The `HeuristicAgent` plays cards by five rules. If its partner is already winning the trick, it plays its lowest card. Otherwise it plays the cheapest card that wins the trick, or its lowest card if none does; side-suit cards count as lower than trumps, so it keeps its trumps. When it leads, it cashes an ace of a side suit (from its shortest suit, where the opponents are least likely to trump it), otherwise it leads the lowest card of its longest side suit. It needs no memory of earlier tricks. On duplicate deals with the same bidding, it wins about 7.6 points per round against random card play. Who is winning a trick is decided by `game.winning_index`, which the engine, the encoding and the `HeuristicAgent` share.

### Rebuilding a round

`TarneebRound.from_state(...)` rebuilds a round from its state, for example to start training from a specific position. Rounds can only be rebuilt between tricks, because the current trick is not passed in. To rebuild a round in the middle of the bidding, also pass `last_call`, `current_player`, `call_counter` and `multiplier`; during play, `multiplier` is needed for the scoring. The last completed trick is not restored yet. The order of the calls is rebuilt by replaying the calls with the turn rules; calls that don't fit the turn order raise a `ValueError`.

### Encoding for a neural network

`encoding.encode(observation)` turns an `Observation` into a vector of 1,374 floats, one token per turn for a network that remembers the earlier turns of the round. The layout, the reasons behind it and `describe()` are documented in [docs/encoding.md](docs/encoding.md).
