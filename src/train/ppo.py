import math
from collections import defaultdict

import numpy as np
import torch

from model.networks import TarneebValueNet, TarneebPolicyNet, masked_distribution
from train.rollout import Batch, PhaseBatch, SeatRound


def compute_gae(rewards, values, discount_factor=1.0, gae_lambda=0.95):
    # rewards, values: (T,) or (B, T)
    values = values.detach()
    shifted = torch.cat((values[..., 1:], values.new_zeros(*values.shape[:-1], 1)), dim=-1)    # value after the last decision is 0
    deltas = rewards + discount_factor * shifted - values
    discounting = torch.pow(gae_lambda * discount_factor, torch.arange(values.shape[-1], device=values.device))
    advantages = (discounting * deltas).flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1]) / discounting
    returns = advantages + values
    return advantages, returns


def ppo_loss(new_log_probs, old_log_probs, advantages, clip_eps=0.2):
    old_log_probs = old_log_probs.detach()
    advantages = advantages.detach()
    ratio = torch.exp(new_log_probs - old_log_probs)
    update_score = ratio * advantages
    clipped_adv = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(update_score, clipped_adv).mean()
    return policy_loss


@torch.no_grad()
def compute_advantages(seat_rounds: list[SeatRound], critic: TarneebValueNet, discount_factor=1.0,
                       gae_lambda=0.95) -> tuple[list[np.ndarray], list[np.ndarray]]:
    # GAE per seat-round over its calls, then its plays
    chain_lengths = [len(r.calls.actions) + len(r.plays.actions) for r in seat_rounds]
    states = np.concatenate([states for r in seat_rounds for states in (r.calls.states, r.plays.states)])
    device = next(critic.parameters()).device
    values = critic(torch.from_numpy(states).to(device)).cpu()

    advantages, returns = [], []
    for r, chain_values in zip(seat_rounds, torch.split(values, chain_lengths)):
        rewards = torch.zeros_like(chain_values)
        rewards[-1] = r.reward
        adv, ret = compute_gae(rewards, chain_values, discount_factor, gae_lambda)
        advantages.append(adv)
        returns.append(ret.numpy())
    all_adv = torch.cat(advantages)
    all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)
    return [adv.numpy() for adv in torch.split(all_adv, chain_lengths)], returns


@torch.no_grad()
def _record_ratio_stats(stats: dict[str, list[float]], phase: str, new_log_probs, old_log_probs, clip_eps):
    # approx_kl: how far the policy moved since the rollout (>= 0, estimates KL(old || new))
    # clip_frac: share of the decisions whose ratio left [1 - clip_eps, 1 + clip_eps]
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    stats[f"{phase}_approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
    stats[f"{phase}_clip_frac"].append(((ratio - 1).abs() > clip_eps).float().mean().item())


def ppo_update(policy: TarneebPolicyNet, critic: TarneebValueNet, policy_opt: torch.optim.Optimizer,
               value_opt: torch.optim.Optimizer, batch: Batch, clip_eps=0.2, minibatch_size=256, epochs: int = 5,
               max_grad_norm=0.5, kl_coef=0.5, entropy_coef=0.01, update_policy: bool = True) -> dict[str, float]:
    # returns the statistics averaged over all steps; the call_ ones and anchor_kl only when the batch has calls
    # update_policy False: only the critic learns (warm-up), the policy statistics are still measured
    device = next(policy.parameters()).device
    all_plays = PhaseBatch(*(t.to(device) for t in batch.plays))
    all_calls = PhaseBatch(*(t.to(device) for t in batch.calls))
    play_count = all_plays.observations.shape[0]
    call_count = all_calls.observations.shape[0]
    num_minibatches = math.ceil(play_count / minibatch_size)    # the calls get cut into just as many slices
    stats = defaultdict(list)

    for _ in range(epochs):
        play_slices = torch.tensor_split(torch.randperm(play_count, device=device), num_minibatches)
        call_slices = torch.tensor_split(torch.randperm(call_count, device=device), num_minibatches)
        for play_idx, call_idx in zip(play_slices, call_slices):
            plays = PhaseBatch(*(field[play_idx] for field in all_plays))
            calls = PhaseBatch(*(field[call_idx] for field in all_calls))

            old_play_log_probs = plays.log_probs
            play_advantages = plays.advantages
            value_targets = plays.returns
            playing_policy_logits, _ = policy.playing_logits(plays.observations)
            play_dist = masked_distribution(playing_policy_logits, plays.legal_masks)
            new_play_log_probs = play_dist.log_prob(plays.actions)
            play_loss = ppo_loss(new_play_log_probs, old_play_log_probs, play_advantages, clip_eps)
            play_entropy = play_dist.entropy().mean()
            policy_loss = play_loss - entropy_coef * play_entropy    # calls get none: the KL anchor contains one
            stats["play_loss"].append(play_loss.item())
            stats["play_entropy"].append(play_entropy.item())
            _record_ratio_stats(stats, "play", new_play_log_probs, old_play_log_probs, clip_eps)

            value_pred = critic(plays.states)

            if len(call_idx) > 0:
                old_call_log_probs = calls.log_probs
                call_logits = policy.call_logits(calls.observations)
                call_dist = masked_distribution(call_logits, calls.legal_masks)
                new_call_log_probs = call_dist.log_prob(calls.actions)
                call_advantages = calls.advantages
                call_returns = calls.returns
                call_loss = ppo_loss(new_call_log_probs, old_call_log_probs, call_advantages, clip_eps)
                call_entropy = call_dist.entropy().mean()
                anchor_dist = torch.distributions.Categorical(probs=calls.anchor_probs)
                anchor_kl = torch.distributions.kl_divergence(call_dist, anchor_dist).mean()   # KL(policy || heuristic)
                policy_loss = policy_loss + call_loss + kl_coef * anchor_kl
                stats["call_loss"].append(call_loss.item())
                stats["call_entropy"].append(call_entropy.item())
                stats["anchor_kl"].append(anchor_kl.item())
                _record_ratio_stats(stats, "call", new_call_log_probs, old_call_log_probs, clip_eps)

                value_call_pred = critic(calls.states)

                value_pred = torch.cat([value_pred.flatten(), value_call_pred], dim=0)
                value_targets = torch.cat([value_targets.flatten(), call_returns], dim=0)

            value_loss = torch.nn.functional.mse_loss(value_pred, value_targets)

            if update_policy:
                policy_opt.zero_grad()
                policy_loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                policy_opt.step()
                stats["grad_norm"].append(grad_norm.item())     # before clipping

            value_opt.zero_grad()
            value_loss.backward()
            value_opt.step()
            stats["value_loss"].append(value_loss.item())

    return {name: float(np.mean(values)) for name, values in stats.items()}
