# Encoding

`encoding.encode(observation)` in `../src/model/encoding.py` turns an `Observation` into a vector of 1,374 floats. It is meant as one token per turn for a network that remembers the earlier turns of the round.

Seats are relative to the observing player: self, left (plays next), partner, right.

## Layout

| Section | Size | Contents and why |
|---|---|---|
| `phase` | 2 | bidding / playing; both 0 once the round is over |
| `hand` | 52 | own cards |
| `start` | 4 | who started the bidding |
| `dakek_first` | 4 | the dakek that changes the rules (bid order, minimum bid 10 Sans) |
| `dakek_all` | 4 | every seat holding a dakek; all of them are public |
| `contract_level` | 7 | highest bid so far, 7–13 |
| `contract_strain` | 5 | its strain; while playing this is the trump, so a separate trump section isn't needed |
| `bidder` | 4 | who made it |
| `multiplier` | 2 | doubled, quadrupled |
| `history` | 32 × 27 | the last 32 calls, **newest first** |
| `trick_leader` | 4 | who led the current trick (only while playing) |
| `trick` | 4 × 52 | current trick: per seat, the card it played |
| `last_trick` | 4 × 52 | previous trick, same layout |
| `tricks_won` | 4 | per seat, divided by 13 |
| `scores` | 2 | own team, opponents, divided by 41 |

Everything is 0 or 1 except `tricks_won` and `scores`.

## One call in the history (27 entries)

| Part | Size | Contents |
|---|---|---|
| `who` | 4 | the seat that made the call |
| `level` | 7 | for a bid: 7–13 |
| `strain` | 5 | for a bid: ♣ ♦ ♥ ♠ Sans |
| `word` | 11 | for a word call: JUSTDAKEK … NO |

A bid sets `level` and `strain`, a word call sets `word`; an empty slot is all 0.

## Design choices

- **History newest first:** the most recent call is always in slot 0, the one before in slot 1, and so on. With a fixed-size input the network learns per position, so "partner just said ASKDOUBLE" always looks the same. Calls older than 32 drop out; the longest bidding measured had 29 calls.
- **Bids as level + strain:** what the network learns about "a hearts bid" carries over between levels, and a slot takes 27 entries instead of 50.
- **Who played which card in the previous trick:** the `Observation` lists the previous trick in play order but doesn't say who led it. The current leader won it, so the encoder finds the winning card with the trick rule, and that card's position gives the leader. `_winning_index` copies the trick rule from `game.py`: if the rule changes, change both.
- **Only what the `Observation` shows:** the current and the previous trick together hold every card played since the player's last turn, so a network with memory can rebuild all played cards itself. Card counting (voids, cards still out) is left to that memory.
- **Call order:** comes from `Observation.call_history`, `(seat, call)` pairs in the order they were made.

## Critic input

`encoding.encode_critic(observation, round_.hands, round_.played)` gives the input of the value network (critic): the seat's normal encoding, followed by what the seat can't see. 1,738 floats in total. Only for training: the policy never gets it.

| Section | Size | Contents and why |
|---|---|---|
| encoding | 1,374 | `encode(observation)`, unchanged |
| `other_hands` | 156 | per seat (left, partner, right): the cards it still holds |
| `played` | 208 | per seat (self, left, partner, right): every card it has played this round, the current trick included |

- **No memory needed:** with every hand and every played card known, the state is complete, so the critic can be a plain MLP.
- **Who played what instead of the full trick order:** what is still in the hands decides the rest of the round. Who played which card is what the players' memories hold (voids, signals), so it can change how they play. The order of the earlier tricks hardly matters, and it would cost 13 × 208 entries.
- **Every card exactly once:** own hand + `other_hands` + `played` together contain all 52 cards.

## Version and checking by eye

`ENCODING_VERSION` changes with every change to the layout. Save it with any stored encodings and check it when loading, so old encodings never mix in.

`encoding.describe(vector)` shows an encoding in words, for example seat 3 in the third trick of seed 419616:

```
phase PLAYING | start self | dakek - (all: -)
hand ♥2  ♠2  ♦4  ♦5  ♠5  ♠6  ♥9  ♠10  ♣A  ♦A  ♥A
contract 8♠ by self
calls, newest first: right:PASS partner:PASS left:JUSTINHELPER self:8♠ right:PASS partner:HELPER left:8♥ self:7♠
trick (led by partner): partner:♠4  right:♠3  | last trick: self:♦2  left:♦7  partner:♦K  right:♦6
tricks won self 1 left 0 partner 1 right 0
scores own -5, opponents 12
```
