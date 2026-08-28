# UMI relative end-effector workflow (train → deploy on Piper)

End-to-end workflow for UMI-style data with **relative end-effector actions**:
load a raw absolute-pose dataset, train **ACT** or **π0.5**, and deploy to a
**Piper** arm (sync in-process, or async gRPC server + robot client).

Ported from the `lerobot-fei-v5.0-umi-unified` research repo onto this branch's
native `use_relative_ee` implementation.

## Data contract

- Raw dataset: `action` = absolute 7-D `[x, y, z, axis-angle(3), gripper]`,
  one camera key (e.g. 480×640 RGB @30 fps), e.g.
  `sroi/sroiv2_strawberry_picking_lab_1459_occlusion` (local root
  `/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_1459_occlusion`).
- With `--policy.use_relative_ee=true` the dataset factory derives, in memory:
  - model action = 10-D `[Δxyz(3), rot6d(6), gripper(1)]` relative to the
    chunk-start EE pose (one anchor per chunk),
  - model state = 20-D two-pose state `[inv(T_curr)@T_prev, identity]` from
    consecutive frames (fetched via the leading `-1` action delta index).
- Stats are computed on the train split only and injected into eval splits.
- Processors (`relative_ee_derive_state` → `relative_ee_actions` →
  `relative_ee_state`, post: `absolute_ee_actions`) are serialized into each
  checkpoint; deployment scripts load them via `make_pre_post_processors`.

## Training

```bash
# ACT (ResNet-50 + VAE)
bash examples/umi_relative_ee/shell_scripts/train_act_umi_relative_ee.sh

# π0.5 LoRA, uniform rank 16
bash examples/umi_relative_ee/shell_scripts/train_pi05_lora.sh

# π0.5 split-rank LoRA (PaliGemma r16 / Gemma expert r32) — recommended
bash examples/umi_relative_ee/shell_scripts/run_pi05_openpi_split_lora_umi.sh 4
```

Both entrypoints are thin aliases over `lerobot-train`; any standard flag can
be appended. `--policy.chunk_size=30 --policy.n_action_steps=30` is the tested
recipe. Deployment via the RTC engine re-anchors leftover chunks in SE(3);
the sync engine requires `--policy.n_action_steps=1`.

## Deploying on the Piper

Hardware stack (outside lerobot):

- `sroi-piper` repo — Piper CAN driver (`piper_sdk`), DM4310 gripper module,
  and the `piper_sroiv2.urdf` used for FK/IK. Resolved from `$SROI_PIPER_SRC`,
  `<repo_root>/sroi-piper/src`, or the sibling
  `lerobot-fei-v5.0-umi-unified/sroi-piper/src` checkout.
- `placo` (FK/IK), `pyrealsense2` (D405 camera), `pynput` (keyboard), `pyserial`
  (external gripper). Install with:
  `uv sync --extra placo-dep --extra intelrealsense --extra pynput-dep --extra pyserial-dep`
  plus `uv pip install piper_sdk` on the robot host.

### Sync (single machine, policy in-process)

```bash
uv run examples/umi_relative_ee/deploy_umi_relative_ee_piper.py \
  --pretrained_path outputs/train/<run>/checkpoints/<step>/pretrained_model \
  --task "pick the strawberry"   # required for π0.5 / SmolVLA prompts
```

FK → 7-D state `[1,7]` (the processor chains the previous pose internally) →
preprocessor → `predict_action_chunk` → one postprocessor call (single chunk
anchor) → absolute 7-D queue → `EEBoundsAndSafety` + `InverseKinematicsEEToJoints`
→ `write_joints` / gripper. `--dry_run` exercises the camera path without the arm.

### Async (GPU server + robot client)

```bash
# GPU host
uv run examples/umi_relative_ee/async_umi_relative_ee_policy_server.py \
  --host 0.0.0.0 --port 8080

# Robot host
uv run examples/umi_relative_ee/async_umi_relative_ee_piper_client.py \
  --server_address <gpu-host>:8080 \
  --pretrained_path outputs/train/<run>/checkpoints/<step>/pretrained_model \
  --policy_type act --task "pick the strawberry"   # task only needed for π0.5
```

The client sends the explicit `np.stack([previous_ee, current_ee])` state pair
plus HWC images; the server enforces the `(2, 7)` contract, resizes images,
runs one preprocessor → `predict_action_chunk` → postprocessor pass, and
streams back absolute 7-D `TimedAction`s. The client's `ActionBuffer` merges
overlapping chunks with `latest_only` aggregation.

## Differences vs the v5.0 reference implementation

| v5.0 (`lerobot-fei-v5.0-umi-unified`) | this repo |
|---|---|
| `--policy.use_umi_relative_ee` | `--policy.use_relative_ee` |
| `Umi*Step` processors (`umi_*` registry names) | `RelativeEE*Step` (`relative_ee_*`) |
| `umi_rot6d_identity_norm` (identity rot6d stats) | not ported — dataset-derived stats |
| `flow_matching_padding_mode=masked_subspace` | not ported — default full-width head (Option A) |
| `umi_state_window` (W-pose state, W>2) | fixed two-pose 20-D state |
| SO(3)-safe ensemble aggregate fns | `latest_only` aggregation |
| offline `--validation_dataset` / `--val_freq` | use `--dataset.eval_split` or train-only |
| `--peft.rank_pattern/--peft.alpha_pattern` (fork) | ported into upstream `PeftConfig` |
| eval/open-loop/viz/mock/ablation scripts | not ported (core workflow only) |

The math is identical: 7-D absolute ↔ 10-D rot6d-relative, 20-D two-pose
state, chunk anchored at the current EE pose, row-based rot6d.
