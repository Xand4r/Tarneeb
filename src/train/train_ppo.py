import dataclasses
import os
import random
import time
from pathlib import Path

import torch

from agents import HeuristicAgent, RLAgent
from model.networks import TarneebPolicyNet, TarneebValueNet
from train import ppo, rollout
from train.evaluate import WordUsage, evaluation, evaluation_against
from train.pretrain_bidding import BATCH_SIZE, DATA_DIR, MODELS_DIR, VAL_CHUNKS, evaluate, pick_device, train_epoch
from train.progress_plot import ProgressPlot

# Run from src/: python -m train.train_ppo

PRETRAINED = MODELS_DIR / "pretrain_earlystopping3_v2.pt"


@dataclasses.dataclass
class TrainState:
    # everything besides weights and optimizers that a resumed run needs; saved with dataclasses.asdict
    iteration: int = 0                      # the next iteration to run
    own_bidding: bool = False               # True: the agent bids itself and its calls get trained
    switch_iteration: int | None = None
    best_score: float = float("-inf")       # best evaluation score since the bidding last changed hands
    history: list[dict] = dataclasses.field(default_factory=list)     # the statistics of every iteration


def save_checkpoint(path: Path, policy: TarneebPolicyNet, config: dict, critic: TarneebValueNet,
                    policy_opt: torch.optim.Optimizer, value_opt: torch.optim.Optimizer, state: TrainState) -> None:
    # written next to the old file first: a crash while saving can't destroy the last good checkpoint
    unfinished = path.with_suffix(".tmp")
    torch.save({
        "state_dict": policy.state_dict(),      # the same keys as the pretrained checkpoint
        "config": config,
        "critic": critic.state_dict(),
        "policy_opt": policy_opt.state_dict(),
        "value_opt": value_opt.state_dict(),
        "train_state": dataclasses.asdict(state),
    }, unfinished)
    os.replace(unfinished, path)


def retrain_calling_head(policy: TarneebPolicyNet, num_chunks: int) -> tuple[float, float]:
    # trains only the calling head on the BC data, the backbone frozen: gives the head back what the backbone's
    # changes during heuristic bidding took from it; returns the BC validation loss before and after
    paths = sorted(DATA_DIR.glob("chunk_*.npz"))
    train_paths, val_paths = paths[:-VAL_CHUNKS][:num_chunks], paths[-VAL_CHUNKS:]
    home = next(policy.parameters()).device
    device = pick_device()
    criterion = torch.nn.CrossEntropyLoss()
    policy.to(device)
    for param in policy.parameters():
        param.requires_grad = False
    for param in policy.calling_head.parameters():
        param.requires_grad = True
    head_opt = torch.optim.Adam(policy.calling_head.parameters(), lr=1e-3)
    before = evaluate(policy, criterion, val_paths, BATCH_SIZE, device)
    train_epoch(policy, head_opt, criterion, train_paths, BATCH_SIZE, device)
    after = evaluate(policy, criterion, val_paths, BATCH_SIZE, device)
    for param in policy.parameters():
        param.requires_grad = True
    policy.to(home)
    return before, after


def log_line(stats: dict) -> str:
    bidding = "own" if stats["own_bidding"] else "heuristic"
    line = (f"it {stats['iteration']:5d} | bids: {bidding:9s} | {stats['seconds']:4.1f} s"
            f" | value {stats['value_loss']:.3f} | kl {stats['play_approx_kl']:.4f}"
            f" | clip {stats['play_clip_frac']:.2f} | entropy {stats['play_entropy']:.3f}")
    if "anchor_kl" in stats:
        line += f" | calls: kl {stats['call_approx_kl']:.4f}, anchor {stats['anchor_kl']:.3f}"
    if "eval_mean" in stats:
        line += f" | eval {stats['eval_mean']:+.2f} ± {stats['eval_se']:.2f}"
        if "changed_calls" in stats:
            line += f", card play only {stats['card_eval_mean']:+.2f}, other calls {stats['changed_calls']:.0%}"
    if "reference_eval_mean" in stats:
        line += f", vs. old self {stats['reference_eval_mean']:+.2f} ± {stats['reference_eval_se']:.2f}"
    if "benchmark_eval_mean" in stats:
        line += f", vs. benchmark {stats['benchmark_eval_mean']:+.2f} ± {stats['benchmark_eval_se']:.2f}"
        word, change = max(stats["word_usage_change"].items(), key=lambda item: abs(item[1]))
        line += f", largest word change {word} {change:+.1f} pp"
    if stats["critic_only"]:
        line += " | critic warm-up"
    return line


def load_policy(path: Path, device: torch.device) -> TarneebPolicyNet:
    ckpt = torch.load(path, map_location="cpu")
    policy = TarneebPolicyNet(**ckpt["config"]).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    return policy


def decayed_lr(iteration: int, first: int, last: int, start_lr: float, end_lr: float) -> float:
    # falls by the same percentage every iteration, from start_lr at first to end_lr at last
    progress = min(max((iteration - first) / max(last - first, 1), 0.0), 1.0)
    return start_lr * (end_lr / start_lr) ** progress


def main(run_name: str, start_from: Path = PRETRAINED, resume_from: Path | None = None, iterations: int = 2000,
         switch_at: int | None = None, critic_warmup: int = 20, head_retrain_chunks: int = 12,
         rounds_per_batch: int = 256, eval_every: int = 10, eval_deals: int = 1000, snapshot_every: int = 500,
         reference: Path | None = None, benchmark: Path | None = None, reference_deals: int = 2000,
         seed: int = 0, policy_lr=3e-4, policy_lr_end: float | None = None, lr_decay_from: int = 0, critic_lr=1e-3,
         clip_eps=0.2, minibatch_size=256, epochs=5, max_grad_norm=0.5, kl_coef=0.5, entropy_coef=0.01,
         discount_factor=1.0, gae_lambda=0.95) -> None:
    # switch_at: the iteration from which the agent bids itself (None: never)
    # critic_warmup: iterations at the start and after the switch in which only the critic learns
    # head_retrain_chunks: BC chunks (50k decisions each) for retraining the calling head at the switch
    # policy_lr_end: the policy's learning rate falls from policy_lr at iteration lr_decay_from to this one at the end
    # reference: a checkpoint of an older version that the policy gets compared with at every evaluation
    # benchmark: a second, newer one; the use of the word calls gets compared with it too
    run_dir = MODELS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # resume: everything from our own checkpoint; fresh start: only the policy from the pretrained one
    ckpt = torch.load(resume_from if resume_from is not None else start_from, map_location="cpu")
    config = ckpt["config"]
    device = pick_device()
    policy = TarneebPolicyNet(**config).to(device)     # before the optimizers: they keep the parameters' device
    policy.load_state_dict(ckpt["state_dict"])
    critic = TarneebValueNet().to(device)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=policy_lr)
    value_opt = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    state = TrainState()
    if resume_from is not None:
        critic.load_state_dict(ckpt["critic"])
        policy_opt.load_state_dict(ckpt["policy_opt"])
        value_opt.load_state_dict(ckpt["value_opt"])
        state = TrainState(**ckpt["train_state"])

    reference_policy = load_policy(reference, device) if reference is not None else None
    benchmark_policy = load_policy(benchmark, device) if benchmark is not None else None
    word_usage = WordUsage(benchmark_policy) if benchmark_policy is not None else None

    rng = random.Random(seed + state.iteration)        # a resumed run goes on with new random numbers
    torch.manual_seed(seed + state.iteration)
    rl_agent = RLAgent(policy)
    heuristic = HeuristicAgent(random.Random(rng.random()))
    progress = ProgressPlot(run_name, run_dir / "progress.png",
                            reference_name=reference.stem if reference is not None else "",
                            benchmark_name=benchmark.stem if benchmark is not None else "")

    try:
        for iteration in range(state.iteration, iterations):
            start = time.perf_counter()
            lr = policy_lr if policy_lr_end is None else decayed_lr(iteration, lr_decay_from, iterations, policy_lr,
                                                                    policy_lr_end)
            for group in policy_opt.param_groups:       # a resumed optimizer brings its old learning rate along
                group["lr"] = lr
            switch_info = {}
            if not state.own_bidding and switch_at is not None and iteration >= switch_at:
                # retrain first: if it fails, the saved state hasn't switched yet and a resume tries again
                before, after = retrain_calling_head(policy, head_retrain_chunks)
                switch_info = dict(bc_loss_before_retrain=before, bc_loss_after_retrain=after)
                state.own_bidding = True
                state.switch_iteration = iteration
                state.best_score = float("-inf")       # evaluations with own bidding aren't comparable to earlier ones
                print(f"switch: the agent bids itself from iteration {iteration} on; calling head retrained,"
                      f" BC validation loss {before:.4f} -> {after:.4f}")
            bidding_changed_at = state.switch_iteration if state.own_bidding else 0
            critic_only = iteration - bidding_changed_at < critic_warmup

            bid_agent = None if state.own_bidding else heuristic     # None: the agent bids and its calls are recorded
            seat_rounds = rollout.collect_batch(rl_agent, rng, rounds_per_batch, bid_agent)
            advantages, returns = ppo.compute_advantages(seat_rounds, critic, discount_factor=discount_factor,
                                                         gae_lambda=gae_lambda)
            batch = rollout.to_tensors(seat_rounds, advantages, returns)
            stats = ppo.ppo_update(policy, critic, policy_opt, value_opt, batch, clip_eps=clip_eps,
                                   minibatch_size=minibatch_size, epochs=epochs, max_grad_norm=max_grad_norm,
                                   kl_coef=kl_coef, entropy_coef=entropy_coef, update_policy=not critic_only)
            stats.update(iteration=iteration, own_bidding=state.own_bidding, critic_only=critic_only, policy_lr=lr,
                         seconds=time.perf_counter() - start, **switch_info)

            evaluated = iteration % eval_every == 0
            improved = False
            if evaluated:
                result = evaluation(policy, num_deals=eval_deals, rl_calls=state.own_bidding)
                stats.update(eval_mean=result.mean, eval_se=result.se, eval_best_moves=True)
                if state.own_bidding:       # the same deals with the heuristic's bidding: shows the card play alone
                    card_result = evaluation(policy, num_deals=eval_deals)
                    stats.update(changed_calls=result.changed_calls, card_eval_mean=card_result.mean,
                                 card_eval_se=card_result.se)
                if reference_policy is not None:
                    stats["reference_eval_mean"], stats["reference_eval_se"] = evaluation_against(
                        policy, reference_policy, num_deals=reference_deals)
                if benchmark_policy is not None:
                    stats["benchmark_eval_mean"], stats["benchmark_eval_se"] = evaluation_against(
                        policy, benchmark_policy, num_deals=reference_deals)
                    stats["word_usage_change"] = word_usage.changes(policy)
                improved = stats["eval_mean"] > state.best_score
                if improved:
                    state.best_score = stats["eval_mean"]

            state.history.append(stats)
            print(log_line(stats))
            state.iteration = iteration + 1
            if evaluated:
                save_checkpoint(run_dir / "latest.pt", policy, config, critic, policy_opt, value_opt, state)
            if improved:        # one file per bidding mode: their scores aren't comparable
                bidding = "own" if state.own_bidding else "heuristic"
                save_checkpoint(run_dir / f"best_{bidding}_bidding.pt", policy, config, critic, policy_opt,
                                value_opt, state)
            if evaluated:
                progress.update(state.history)
            progress.keep_responsive()
            if state.iteration % snapshot_every == 0:
                save_checkpoint(run_dir / f"iter_{state.iteration:05d}.pt", policy, config, critic, policy_opt,
                                value_opt, state)
    except KeyboardInterrupt:
        print("stopped by hand")
    finally:
        save_checkpoint(run_dir / "latest.pt", policy, config, critic, policy_opt, value_opt, state)
    progress.update(state.history)
    progress.wait_until_closed()        # keeps the plot open after training until you close it


if __name__ == "__main__":
    # the last long run: continues mega_run2 at iteration 20000 with a looser anchor on the heuristic's bidding
    # (kl_coef 0.2 -> 0.05), compared with iterations 10000 and 20000; started again, it goes on where it stopped
    run_name = "mega_run3"
    first_run = MODELS_DIR / "mega_run1" / "iter_10000.pt"
    second_run = MODELS_DIR / "mega_run2" / "iter_20000.pt"
    latest = MODELS_DIR / run_name / "latest.pt"
    main(run_name=run_name, resume_from=latest if latest.exists() else second_run, reference=first_run,
         benchmark=second_run, iterations=25000, policy_lr=3e-5, kl_coef=0.05,
         rounds_per_batch=1024, minibatch_size=1024, eval_every=20, snapshot_every=500)
