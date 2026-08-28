# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Statistics for processor-derived relative end-effector features."""

from __future__ import annotations

import logging

import numpy as np
import torch

from lerobot.processor.relative_ee_processor import absolute_ee_to_relative
from lerobot.utils.constants import ACTION, OBS_STATE

from .compute_stats import RunningQuantileStats

logger = logging.getLogger(__name__)

# rot6d lives at action dims [3:9] within [pos(3), rot6d(6), gripper(1)]. A derived
# 10*W state stacks W such poses, so pose i's rot6d occupies [10i+3, 10i+9).
_ROT6D_ACTION_SLICES: tuple[slice, ...] = (slice(3, 9),)

# Statistics that make every NormalizationMode a no-op on a dimension: MIN_MAX needs
# min=-1/max=1; QUANTILES need q01=q10=-1, q90=q99=1; MEAN_STD needs mean=0/std=1.
# (q50 and count are unused by the normalizer.)
_IDENTITY_ROT6D_STATS: dict[str, float] = {
    "mean": 0.0,
    "std": 1.0,
    "min": -1.0,
    "max": 1.0,
    "q01": -1.0,
    "q10": -1.0,
    "q90": 1.0,
    "q99": 1.0,
}


def _force_identity_rot6d_stats(
    stats: dict[str, dict[str, np.ndarray]], state_window: int = 2
) -> None:
    """Overwrite rot6d statistics in place so normalization leaves rotation unchanged.

    rot6d entries are rotation-matrix rows already bounded in [-1, 1]. Scaling them
    with per-dimension min/max or quantiles distorts their coupled geometry and, for
    near-identity relative rotations, over-weights the near-constant diagonal
    components. Forcing identity makes the normalizer a no-op on rotation, matching
    canonical UMI.
    """
    rot6d_slices = {
        ACTION: _ROT6D_ACTION_SLICES,
        OBS_STATE: tuple(slice(10 * i + 3, 10 * i + 9) for i in range(state_window)),
    }
    for key, slices in rot6d_slices.items():
        feature_stats = stats.get(key)
        if not feature_stats:
            continue
        for stat_name, value in _IDENTITY_ROT6D_STATS.items():
            array = feature_stats.get(stat_name)
            if array is None:
                continue
            for sl in slices:
                array[sl] = value


def compute_relative_ee_stats(
    hf_dataset,
    chunk_size: int,
    state_window: int = 2,
    identity_rot6d: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute statistics for the model-facing relative EE action and state.

    ``state_window`` W extends the state to [t-(W-1) ... t] poses (current LAST,
    flattened 10*W); W=2 is the historical two-pose 20D state. ``identity_rot6d``
    forces identity normalization stats on the six rotation dims of every pose.
    """
    actions = np.asarray(hf_dataset[ACTION], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(
            "Relative EE requires action shape [frames, 7] with [xyz, axis-angle, gripper], "
            f"got {actions.shape}"
        )
    if chunk_size < 1:
        raise ValueError(f"Relative EE requires chunk_size >= 1, got {chunk_size}")
    if state_window < 2:
        raise ValueError(f"Relative EE requires state_window >= 2, got {state_window}")

    episode_indices = np.asarray(hf_dataset["episode_index"])
    action_stats = RunningQuantileStats()
    state_stats = RunningQuantileStats()
    num_action_targets = 0
    num_states = 0

    for episode_index in np.unique(episode_indices):
        frame_indices = np.flatnonzero(episode_indices == episode_index)
        if len(frame_indices) == 0:
            continue
        episode_actions = torch.from_numpy(actions[frame_indices])

        history_offsets = torch.arange(state_window - 1, -1, -1)
        history_indices = (torch.arange(len(frame_indices))[:, None] - history_offsets[None, :]).clamp_min(0)
        state_window_poses = episode_actions[history_indices]
        current = episode_actions[:, None, :].expand_as(state_window_poses)
        relative_state = absolute_ee_to_relative(current, state_window_poses).flatten(start_dim=1)
        state_stats.update(relative_state.numpy())
        num_states += len(relative_state)

        for batch_start in range(0, len(frame_indices), 20_000):
            base_indices = torch.arange(batch_start, min(batch_start + 20_000, len(frame_indices)))
            offsets = torch.arange(chunk_size)
            target_indices = base_indices[:, None] + offsets[None, :]
            valid = target_indices < len(frame_indices)
            targets = episode_actions[target_indices[valid]]
            references = episode_actions[base_indices[:, None].expand_as(target_indices)[valid]]
            relative_actions = absolute_ee_to_relative(references, targets)
            action_stats.update(relative_actions.numpy())
            num_action_targets += len(relative_actions)

    if num_states < 2 or num_action_targets < 2:
        raise ValueError("Relative EE statistics require at least two selected dataset frames")

    logger.info(
        "Computed relative EE statistics from %d states and %d unpadded action targets",
        num_states,
        num_action_targets,
    )

    stats = {
        ACTION: action_stats.get_statistics(),
        OBS_STATE: state_stats.get_statistics(),
    }
    if identity_rot6d:
        _force_identity_rot6d_stats(stats, state_window=state_window)
    return stats
