#!/usr/bin/env bash
set -euo pipefail

# Higher-capacity OpenPI-style split-rank π0.5 LoRA for the 10-D UMI task.
# Usage: bash examples/umi_relative_ee/shell_scripts/run_pi05_openpi_split_lora_umi.sh [2|4]
#
# The global rank applies to the PaliGemma language model. PEFT rank/alpha
# patterns override the Gemma action expert to rank/alpha 32/32.
#
# NOTE vs the v5.0 runbook: this repo trains with the default full-width
# flow-matching action head (no --policy.flow_matching_padding_mode knob).

BATCH_SIZE="${1:-4}"
case "${BATCH_SIZE}" in
  2)
    TRAIN_STEPS=200000
    WARMUP_STEPS=2000
    SAVE_FREQ=25000
    ;;
  4)
    TRAIN_STEPS=100000
    WARMUP_STEPS=1000
    SAVE_FREQ=12500
    ;;
  *)
    echo "batch size must be 2 or 4" >&2
    exit 2
    ;;
esac

DATASET_REPO_ID="${DATASET_REPO_ID:-sroi/sroiv2_strawberry_picking_lab_1459_occlusion}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_1459_occlusion}"
RUN_NAME="pi05_openpi_split_lora_umi_1459_bs${BATCH_SIZE}"
OUTPUT_DIR="outputs/train/${RUN_NAME}"
POLICY_REPO_ID="zfff/${RUN_NAME}"

LORA_TARGET='.*\.(paligemma|gemma_expert)\..*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
EXPERT_PATTERN='.*\.gemma_expert\..*'

exec env HF_HUB_OFFLINE=1 uv run \
  examples/umi_relative_ee/train_pi05_lora.py \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.use_relative_ee=true \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=false \
  --policy.chunk_size=30 \
  --policy.n_action_steps=30 \
  --policy.optimizer_lr=0.00005 \
  --policy.scheduler_decay_lr=0.000005 \
  --policy.scheduler_warmup_steps="${WARMUP_STEPS}" \
  --policy.scheduler_decay_steps="${TRAIN_STEPS}" \
  --policy.repo_id="${POLICY_REPO_ID}" \
  --policy.push_to_hub=false \
  --peft.method_type=LORA \
  --peft.r=16 \
  --peft.lora_alpha=16 \
  --peft.rank_pattern="{'${EXPERT_PATTERN}': 32}" \
  --peft.alpha_pattern="{'${EXPERT_PATTERN}': 32}" \
  --peft.target_modules="${LORA_TARGET}" \
  --peft.full_training_modules='["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]' \
  --batch_size="${BATCH_SIZE}" \
  --num_workers=8 \
  --prefetch_factor=2 \
  --seed=1000 \
  --steps="${TRAIN_STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --log_freq=50 \
  --env_eval_freq=0 \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${RUN_NAME}" \
  --wandb.enable=true \
  --wandb.project=lerobot
