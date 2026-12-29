# Final bot and training statistics

- `tarneeb_bot.pt`: the final policy network after 25,000 iterations (weights and layer sizes only; the critic and the optimizers, which only the training needs, are left out)
- `training_stats.csv`: the statistics of the whole training, one row per iteration

## Strength of the final bot

Measured on 8,000 fresh duplicate deals, in points per round (own team minus the other team, ± standard error), both sides making their best moves:

| Opponent | Points per round |
|---|---|
| `HeuristicAgent` | +2.83 ± 0.08 |
| `HeuristicAgent`, which also bids for both sides (card play only) | +1.32 ± 0.06 |
| the bot's version from iteration 20,000 | +0.56 ± 0.07 |

## Using the bot

From `src/`:

```python
import torch
from agents import RLAgent
from model.networks import TarneebPolicyNet

checkpoint = torch.load("../results/tarneeb_bot.pt", map_location="cpu")
policy = TarneebPolicyNet(**checkpoint["config"])
policy.load_state_dict(checkpoint["state_dict"])
bot = RLAgent(policy)       # one agent can play several seats, e.g. TarneebGame.play([human, bot, bot, bot])
```

`RLAgent` draws its moves from the network's probabilities. The scores above were measured with the most likely move instead.

## Settings of the last run

`mega_run3` continued from iteration 20,000 with these arguments of `train_ppo.main`: `iterations=25000, policy_lr=3e-5, kl_coef=0.05, rounds_per_batch=1024, minibatch_size=1024, eval_every=20`. `reference` and `benchmark` were the versions from iterations 10,000 and 20,000.

## Columns of `training_stats.csv`

Empty cells were not measured in that iteration. The evaluations ran every 10 iterations up to 1,500 and every 20 after that. All scores are points per round, own team minus the other team; `_se` is the standard error.

| Column | Meaning |
|---|---|
| `iteration` | 0 to 24,999 |
| `run` | the training went on in three runs: `mega_run1` (from 0), `mega_run2` (from 10,000), `mega_run3` (from 20,000, with a looser anchor on the heuristic's bidding: `kl_coef` 0.05 instead of 0.2) |
| `own_bidding` | 1: the bot bids itself (from iteration 1,000 on); 0: the heuristic bids for it |
| `critic_only` | 1: warm-up in which only the critic learns |
| `policy_lr` | learning rate of the policy; recorded from iteration 10,000 on |
| `seconds` | duration of the iteration without the evaluation |
| `eval_mean`, `eval_se` | score against the `HeuristicAgent` |
| `eval_best_moves` | 1: both sides made their best moves in the evaluation. 0 (before iteration 1,500): moves were drawn at random, so these scores aren't comparable with the later ones |
| `card_eval_mean`, `card_eval_se` | the same with the heuristic bidding for both sides: the card play alone |
| `changed_calls` | share of the bot's calls (0 to 1) that the heuristic would have made differently |
| `reference_eval_mean`, `reference_eval_se` | score against the bot's version from iteration 10,000 |
| `benchmark_eval_mean`, `benchmark_eval_se` | score against the bot's version from iteration 20,000 |
| `value_loss` | the critic's error (mean squared) |
| `grad_norm` | size of the policy's gradient before clipping |
| `play_loss`, `call_loss` | PPO loss of the card play and of the calls |
| `play_entropy`, `call_entropy` | randomness of the card play and of the calls |
| `play_approx_kl`, `call_approx_kl` | how far the policy moved in the iteration |
| `play_clip_frac`, `call_clip_frac` | share of the decisions that PPO clipped |
| `anchor_kl` | distance of the bot's calls to the heuristic's: KL(bot \|\| heuristic) |
| `bc_loss_before_retrain`, `bc_loss_after_retrain` | only at iteration 1,000: validation loss of the calling head before and after it was retrained on the heuristic's calls |
| `word_change_<WORD>` | how much more often the bot makes this word call than its version from iteration 20,000 in the same situations, in percentage points of all calls |

For smooth curves, average over neighbouring rows: about 200 for the training values, about 10 to 25 evaluations for the scores and the word calls.
