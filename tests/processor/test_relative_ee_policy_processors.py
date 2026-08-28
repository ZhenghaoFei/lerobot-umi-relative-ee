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

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.act.configuration_act import ACTConfig  # noqa: E402
from lerobot.policies.act.processor_act import make_act_pre_post_processors  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: E402
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors  # noqa: E402
from lerobot.processor import (  # noqa: E402
    AbsoluteEEActionsStep,
    RelativeEEActionsStep,
    RelativeEEDeriveStateStep,
    RelativeEEStateStep,
    tokenizer_processor,  # noqa: E402
)
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402


def test_relative_ee_policy_pipelines(monkeypatch):
    monkeypatch.setattr(
        tokenizer_processor.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: object()
    )
    stats = {
        OBS_STATE: {"min": torch.zeros(20), "max": torch.ones(20)},
        ACTION: {"min": torch.zeros(10), "max": torch.ones(10)},
    }
    configs_and_builders = [
        (ACTConfig(use_relative_ee=True, device="cpu"), make_act_pre_post_processors),
        (SmolVLAConfig(use_relative_ee=True, device="cpu"), make_smolvla_pre_post_processors),
        (PI05Config(use_relative_ee=True, device="cpu"), make_pi05_pre_post_processors),
    ]

    for config, builder in configs_and_builders:
        config.input_features = {OBS_STATE: PolicyFeature(FeatureType.STATE, (20,))}
        config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (10,))}
        preprocessor, postprocessor = builder(config, stats)

        assert config.action_delta_indices == [-1, *range(config.chunk_size)]
        assert any(isinstance(step, RelativeEEDeriveStateStep) for step in preprocessor.steps)
        assert any(isinstance(step, RelativeEEActionsStep) for step in preprocessor.steps)
        assert any(isinstance(step, RelativeEEStateStep) for step in preprocessor.steps)
        assert any(isinstance(step, AbsoluteEEActionsStep) for step in postprocessor.steps)


def test_act_relative_ee_rejects_temporal_ensembling():
    with pytest.raises(ValueError, match="does not support temporal ensembling"):
        ACTConfig(
            use_relative_ee=True,
            temporal_ensemble_coeff=0.01,
            n_action_steps=1,
            device="cpu",
        )


def test_rot6d_identity_norm_flag_threads_to_stats():
    """All three relative-EE policies expose the knob; datasets factory picks it up."""
    from lerobot.datasets.factory import _relative_ee_stats_kwargs

    act_kwargs = _relative_ee_stats_kwargs(
        type("Cfg", (), {"trainable_config": ACTConfig(use_relative_ee=True, rot6d_identity_norm=True)})()
    )
    pi05_kwargs = _relative_ee_stats_kwargs(
        type("Cfg", (), {"trainable_config": PI05Config(use_relative_ee=True, rot6d_identity_norm=True)})()
    )
    smol_kwargs = _relative_ee_stats_kwargs(
        type("Cfg", (), {"trainable_config": SmolVLAConfig(use_relative_ee=True, rot6d_identity_norm=True)})()
    )
    default_kwargs = _relative_ee_stats_kwargs(
        type("Cfg", (), {"trainable_config": PI05Config(use_relative_ee=True)})()
    )
    assert act_kwargs == {"state_window": 2, "identity_rot6d": True}
    assert pi05_kwargs == {"state_window": 2, "identity_rot6d": True}
    assert smol_kwargs == {"state_window": 2, "identity_rot6d": True}
    assert default_kwargs == {"state_window": 2, "identity_rot6d": False}


def test_identity_rot6d_stats_noop_under_quantiles_normalizer():
    """pi0.5 normalizes with QUANTILES; identity stats must leave rot6d untouched there too."""
    from lerobot.configs import NormalizationMode
    from lerobot.processor import NormalizerProcessorStep

    action = torch.tensor([[0.1, -0.1, 0.05, 0.98, 0.0, -0.05, 0.01, 0.995, 0.03, 0.5]])

    def dim_stats(identity: bool) -> dict:
        base = {"q01": -0.5, "q10": -0.4, "q90": 0.4, "q99": 0.5} if not identity else {
            "q01": -1.0, "q10": -1.0, "q90": 1.0, "q99": 1.0,
        }
        return {k: torch.tensor([v] * 10) for k, v in base.items()} | {
            "min": torch.tensor([-1.0 if identity else -1.0] * 10),
            "max": torch.tensor([1.0] * 10),
            "mean": torch.tensor([0.0] * 10),
            "std": torch.tensor([1.0] * 10),
            "count": torch.tensor(10.0),
        }

    stats = {ACTION: dim_stats(identity=True)}
    # Only the rot6d block [3:9] carries identity stats; xyz+gripper get real ranges.
    for name in ("q01", "q10", "q90", "q99"):
        stats[ACTION][name][:3] = torch.tensor([-0.5 if name in ("q01", "q10") else 0.5])
        stats[ACTION][name][9] = torch.tensor(-0.5 if name in ("q01", "q10") else 0.5)

    step = NormalizerProcessorStep(
        features={ACTION: PolicyFeature(FeatureType.ACTION, (10,))},
        norm_map={FeatureType.ACTION: NormalizationMode.QUANTILES},
        stats=stats,
    )
    normalized = step({ACTION: action.clone()})[ACTION]
    # rot6d block passes through unchanged...
    torch.testing.assert_close(normalized[0, 3:9], action[0, 3:9], rtol=0, atol=1e-6)
    # ...while xyz/gripper are rescaled.
    assert not torch.allclose(normalized[0, :3], action[0, :3])
    assert not torch.allclose(normalized[0, 9], action[0, 9])
