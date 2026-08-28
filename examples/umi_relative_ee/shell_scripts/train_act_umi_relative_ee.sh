#!/usr/bin/env bash
set -euo pipefail

# ACT (ResNet-50 + VAE) on UMI relative-EE data.
# Mirrors the v5.0 ACT recipe minus the umi_state_window knob (this repo uses
# the fixed two-pose 20-D state).
DATASET_REPO_ID="${DATASET_REPO_ID:-sroi/sroiv2_strawberry_picking_lab_1459_occlusion}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_1459_occlusion}"
DATASET_VIDEO_BACKEND="${DATASET_VIDEO_BACKEND:-pyav}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train/act_r50_vae_umi_relative_ee_1459}"
TRAIN_STEPS="${TRAIN_STEPS:-500000}"
SAVE_FREQ="${SAVE_FREQ:-100000}"

uv run examples/umi_relative_ee/train_umi_relative_ee.py \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.use_imagenet_stats=true \
  --dataset.video_backend="${DATASET_VIDEO_BACKEND}" \
  --policy.type=act \
  --policy.use_relative_ee=true \
  --policy.device=cuda \
  --policy.chunk_size=30 \
  --policy.n_action_steps=30 \
  --policy.use_vae=true \
  --policy.vision_backbone=resnet50 \
  --policy.pretrained_backbone_weights=ResNet50_Weights.IMAGENET1K_V1 \
  --policy.optimizer_lr=0.00001 \
  --policy.optimizer_lr_backbone=0.00001 \
  --policy.push_to_hub=false \
  --seed=1000 \
  --steps="${TRAIN_STEPS}" \
  --num_workers=4 \
  --prefetch_factor=4 \
  --persistent_workers=true \
  --log_freq=200 \
  --env_eval_freq=0 \
  --save_checkpoint=true \
  --save_freq="${SAVE_FREQ}" \
  --batch_size=8 \
  --output_dir="${OUTPUT_DIR}" \
  --job_name=act_r50_vae_umi_relative_ee_1459 \
  --wandb.enable=false
