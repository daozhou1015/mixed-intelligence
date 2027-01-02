"""Logical per-policy sampling pools over a shared rollout buffer."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

import pufferlib


@dataclass(frozen=True)
class StratifiedPolicySpec:
    minibatch_size: int
    update_steps: int | None


def _split_ints(value, *, name, count, allow_empty=False):
    if value is None or value == "":
        return []
    raw = list(value) if isinstance(value, (list, tuple)) else [v.strip() for v in str(value).split(",")]
    if len(raw) != count:
        raise pufferlib.APIUsageError(f"{name} must contain exactly {count} comma-separated values")
    values = []
    for item in raw:
        if allow_empty and (item is None or str(item).strip() == ""):
            values.append(None)
        else:
            values.append(int(item))
    return values


def parse_stratified_policy_specs(config, policy_count, horizon, trainable):
    minibatches = _split_ints(
        config.get("mix_ppo_policy_minibatch_sizes"),
        name="mix_ppo_policy_minibatch_sizes", count=policy_count,
    )
    if not minibatches:
        raise pufferlib.APIUsageError(
            "mix_ppo_sampling=stratified requires mix_ppo_policy_minibatch_sizes"
        )
    configured_steps = _split_ints(
        config.get("mix_ppo_policy_update_steps"),
        name="mix_ppo_policy_update_steps", count=policy_count, allow_empty=True,
    ) or [None] * policy_count
    specs = []
    for policy_idx, (minibatch, steps) in enumerate(zip(minibatches, configured_steps)):
        if minibatch < 0 or (trainable[policy_idx] and minibatch == 0):
            raise pufferlib.APIUsageError(
                f"policy {policy_idx} minibatch size must be positive when trainable"
            )
        if minibatch and minibatch % horizon != 0:
            raise pufferlib.APIUsageError(
                f"policy {policy_idx} minibatch size {minibatch} must be divisible by bptt_horizon {horizon}"
            )
        if steps is not None and steps < 0:
            raise pufferlib.APIUsageError(f"policy {policy_idx} update steps must be non-negative")
        specs.append(StratifiedPolicySpec(minibatch, steps))
    return specs


def build_policy_segment_pools(segment_policy_ids, policy_count):
    return [
        torch.nonzero(segment_policy_ids == policy_idx, as_tuple=False).flatten()
        for policy_idx in range(policy_count)
    ]


def resolve_policy_update_steps(specs, pools, *, horizon, update_epochs, trainable):
    resolved = []
    for policy_idx, (spec, pool) in enumerate(zip(specs, pools)):
        if not trainable[policy_idx]:
            resolved.append(0)
            continue
        pool_steps = int(pool.numel()) * horizon
        if pool_steps < spec.minibatch_size:
            raise pufferlib.APIUsageError(
                f"policy {policy_idx} rollout pool has {pool_steps} transitions, smaller than minibatch {spec.minibatch_size}"
            )
        steps = spec.update_steps
        if steps is None:
            steps = int(update_epochs * pool_steps / spec.minibatch_size)
        if steps <= 0:
            raise pufferlib.APIUsageError(f"policy {policy_idx} resolved to zero optimizer steps")
        resolved.append(steps)
    return resolved


def traffic_interaction_labels(frames):
    """Summarize [map, following, Focal entity, pressured Focal entity] per BPTT row."""
    maps, following, focal, pressure = frames.transpose(2, 0, 1)
    same_map = (maps[:, :-2] == maps[:, 1:-1]) & (maps[:, 1:-1] == maps[:, 2:])
    sustained_following = (
        same_map & (following[:, :-2] > 0) & (following[:, 1:-1] > 0) & (following[:, 2:] > 0)
    )

    def same_partner(partner):
        return (
            sustained_following & (partner[:, :-2] > 0)
            & (partner[:, :-2] == partner[:, 1:-1]) & (partner[:, 1:-1] == partner[:, 2:])
        )

    def first_map(matches):
        first = maps[np.arange(len(maps)), matches.argmax(axis=1)]
        return np.where(matches.any(axis=1), first, -1)

    pressured = same_partner(pressure)
    return sustained_following.any(axis=1), first_map(same_partner(focal) | pressured), first_map(pressured)


class TrafficInteractionSampler:
    """Keep the original priority scores and cap reuse within one rollout pool."""

    def __init__(self, frames, minibatch_segments, device, generator):
        following, focal_maps, pressure_maps = traffic_interaction_labels(frames)
        self.following = torch.as_tensor(following, device=device)
        self.focal_maps = torch.as_tensor(focal_maps, device=device)
        self.pressure_maps = torch.as_tensor(pressure_maps, device=device)
        self.pressure = self.pressure_maps >= 0
        self.quota = round(0.10 * minibatch_segments)
        self.size = minibatch_segments
        self.generator = generator
        # Keep the original sampler if the fallback group cannot fill a minibatch.
        self.enabled = self.quota > 0 and following.any() and (~following).sum() >= self.size
        # Keep a same-priority control draw without applying any control gradients.
        self.counts = torch.zeros(len(frames), dtype=torch.int32, device=device)
        self.control_counts = torch.zeros_like(self.counts)

    def select(self, probabilities, control):
        if self.enabled:
            # An exponential race gives weighted draws without replacement, including
            # when the subsequently selected groups vary between minibatches.
            times = torch.empty_like(probabilities).exponential_(generator=self.generator)
            order = (times / probabilities).argsort()
            counts = self.counts[order]
            fresh = order[self.following[order] & (counts == 0)][:self.quota]
            repeat = order[self.pressure[order] & (counts == 1)][:self.quota - fresh.numel()]
            ordinary = order[~self.following[order]][:self.size - fresh.numel() - repeat.numel()]
            selected = torch.cat((fresh, repeat, ordinary))
        else:
            selected = control
        self.control_counts[control] += 1
        self.counts[selected] += 1
        return selected

    def diagnostics(self):
        counts = self.counts.cpu().numpy()
        control = self.control_counts.cpu().numpy()
        following = self.following.cpu().numpy()
        focal_maps = self.focal_maps.cpu().numpy()
        pressure_maps = self.pressure_maps.cpu().numpy()
        focal = focal_maps >= 0
        pressure = pressure_maps >= 0
        repeats = np.maximum(counts - 1, 0)
        metrics = {
            "stratification_active": int(self.enabled),
            "pool_interaction_sequences": int(following.sum()),
            "pool_focal_sequences": int(focal.sum()),
            "pool_pressure_sequences": int(pressure.sum()),
            "unique_interaction_sequences": int(np.count_nonzero(counts[following])),
            "control_unique_interaction_sequences": int(np.count_nonzero(control[following])),
            "unique_focal_sequences": int(np.count_nonzero(counts[focal])),
            "control_unique_focal_sequences": int(np.count_nonzero(control[focal])),
            "pressure_draws": int(counts[pressure].sum()),
            "control_pressure_draws": int(control[pressure].sum()),
            "pressure_repeats": int(repeats[pressure].sum()),
            "ordinary_following_repeats": int(repeats[following & ~pressure].sum()),
        }
        gains = Counter(map(int, focal_maps[focal & (counts > 0)]))
        gains.subtract(map(int, focal_maps[focal & (control > 0)]))
        repeat_maps = Counter()
        for map_id, count in zip(pressure_maps[pressure], repeats[pressure]):
            if count:
                repeat_maps[int(map_id)] += int(count)
        return metrics, gains, repeat_maps


class TrafficSamplingAudit:
    def __init__(self, window=64):
        self.window = window
        self.epochs = 0
        self.coverage_wins = 0
        self.focal_sequences = 0
        self.control_focal_sequences = 0
        self.focal_gains_by_map = Counter()
        self.pressure_repeats_by_map = Counter()

    def add(self, metrics, focal_gains, pressure_repeats):
        """Return the first-window report. The run can continue for full evaluation."""
        if self.epochs >= self.window:
            return None
        self.epochs += 1
        focal = metrics["unique_focal_sequences"]
        control = metrics["control_unique_focal_sequences"]
        self.coverage_wins += focal > control
        self.focal_sequences += focal
        self.control_focal_sequences += control
        self.focal_gains_by_map.update(focal_gains)
        self.pressure_repeats_by_map.update(pressure_repeats)
        if self.epochs != self.window:
            return None

        gain_maps = sum(gain > 0 for gain in self.focal_gains_by_map.values())
        repeat_total = sum(self.pressure_repeats_by_map.values())
        top_map_share = max(self.pressure_repeats_by_map.values(), default=0) / max(repeat_total, 1)
        passed = (
            self.focal_sequences > self.control_focal_sequences
            and self.coverage_wins > self.window / 2 and gain_maps >= 2
            and repeat_total > 0 and top_map_share <= 0.5
        )
        return {
            "rollouts": self.window,
            "coverage_wins": self.coverage_wins,
            "unique_focal_sequences_sum": self.focal_sequences,
            "control_unique_focal_sequences_sum": self.control_focal_sequences,
            "maps_with_focal_coverage_gain": gain_maps,
            "pressure_repeats": repeat_total,
            "top_map_pressure_repeat_share": top_map_share,
            "recommendation": "continue" if passed else "stop",
        }
