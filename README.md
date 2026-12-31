# Tarneeb

A bot for Egyptian Tarneeb that you can sit at a table with. The idea is that it should talk like a human player but learn to play the cards on its own.

In Tarneeb the bidding is also a conversation. Besides bids, players use word calls like HELPER or PASS to tell their partner what they hold. A bot that invents its own signals is useless next to a human partner, so the bidding is tied to the meanings people actually use. The card play has no such constraint, and there the bot learned everything through self-play.

## How it works

- **Bidding.** A rule-based `HeuristicAgent` encodes what the word calls mean at the table. The network first learns to imitate its calls (behaviour cloning). During the self-play training a KL penalty keeps the calls close to the heuristic, so a human can still read them.
- **Card play.** Learned from scratch with PPO in self-play. The network gets no list of the cards played earlier in the round, only what a player at the table can see: its hand, the calls, the current trick and the last one. Remembering the rest is part of the game, so the playing head has an LSTM.
- **Critic.** The value network sees all four hands and every played card. It is only used during training, never when the bot plays.

After 25,000 training iterations the bot scores, on duplicate deals and with its best moves:

| Opponent | Points per round |
|---|---|
| `HeuristicAgent` | +2.83 |
| `HeuristicAgent`, bidding for both sides (card play only) | +1.32 |

More numbers, the training statistics and how to load the bot are in [results/](results/README.md).

## Getting started

Requires Python 3.10+, NumPy, PyTorch and matplotlib. Run everything from `src/` (in PyCharm, mark `src` as Sources Root).

Play against the bot (it takes the other three seats) and record the match to `recordings/`, including the bot's probabilities for every move:

```
python record_match.py [your seat] [seed]
```

`play.py` starts a match for four humans in the terminal, and `show_heuristic.py [seed]` shows how the `HeuristicAgent` bids one deal.

Training, in this order:

```
python -m train.pretraining_data_generation   # bidding dataset from the HeuristicAgent
python -m train.pretrain_bidding               # behaviour cloning -> models/pretrained.pt
python -m train.train_ppo                      # self-play PPO, settings in main() at the end of the file
```

`python -m train.benchmark` measures how fast a machine trains (results in `docs/`).

## Project layout

- `src/tarneeb/`: the game engine (cards, rules, scoring, a full match)
- `src/agents/`: human, random, heuristic and RL agents
- `src/model/`: the encoding of an observation and the networks
- `src/train/`: dataset generation, behaviour cloning, PPO, evaluation
- `docs/`: the [encoding](docs/encoding.md) and the benchmarks
- `results/`: the final bot and its training statistics

An agent is anything with `act(observation, legal_actions) -> int`. Every move (card, bid or word call) is one integer, and `legal_actions` only contains what the rules allow at that moment.

## Rules

These are the house rules the engine implements.

### Basics

Four players, two teams; partners sit opposite each other (seats 0 and 2 against 1 and 3). Each player gets 13 cards, ace high. Turns go in seat order (0, 1, 2, 3). The player after the dealer starts the bidding. The dealer moves on after every round that is played out.

### Dakek

A hand with fewer than 4 high-card points (A = 4, K = 3, Q = 2, J = 1) is a dakek. If someone holds one:

- The calling order changes: both opponents first, then the dakek player's partner, and the dakek player last. Once someone bids, turns go back to normal seat order from the bidder.
- Until the first bid, the minimum bid is 10 Sans. The dakek player may bid from 7. After the first bid, any higher bid is fine.
- If several players hold a dakek, everyone knows it, but only the first one after the dealer changes the rules.

### Bidding

A bid is 7 to 13 tricks plus a strain: ♣ < ♦ < ♥ < ♠ < Sans (no trump). Bids rank by number first, then strain, and every bid must be higher than the last.

On each turn a player either bids or makes a word call. The normal word calls (JUSTDAKEK, HELPER, PASS, JUSTINHELPER, JUSTINPASS) don't change the rules; they are signals. Roughly: HELPER means "I can help", PASS means "I can't help with this", JUSTINHELPER means help in one suit only, JUSTINPASS a very weak hand, and JUSTDAKEK an even weaker one.

After a bid, the other three each get one turn. If none of them bids higher or doubles, the bidding ends and the highest bid becomes the contract. If nobody bids in the first four calls, the cards are reshuffled and the same dealer deals again.

### Double and Quadruple

- A player can call DOUBLE when the other team holds the highest bid. Instead, they can first call ASKDOUBLE; the partner answers YES or NO, then the asker decides. They can only ask once.
- After a DOUBLE no more bids are allowed. The bidding team answers one after the other with QUADRUPLE or NOQUADRUPLE.
- Double multiplies the bidding team's points by 2, Quadruple by 4.

### Play

The highest bidder leads the first trick. You must follow suit if you can; otherwise you may play anything, and you don't have to trump. The highest trump wins the trick, or the highest card of the led suit if there is no trump. The winner leads next.

Each player sees their own hand, who holds a dakek, every call, the contract, the current trick, the last finished trick and how many tricks everyone has won. Older tricks can't be looked at again.

### Scoring

- Contract made: the bidding team scores the tricks it won, the defenders nothing.
- Contract failed: the bidding team loses what it bid, the defenders score their tricks.
- Kaboot (all 13 tricks by the bidding team): 26 points if they bid 13, otherwise 16.
- Double and Quadruple multiply only the bidding team's points, kaboot included.
- A match usually goes to 41 points.

Examples: bid 8, win 9 tricks: +9. Bid 8, win 6: −8, and the defenders get +7. With a Double these become +18 and −16, the defenders still +7.
