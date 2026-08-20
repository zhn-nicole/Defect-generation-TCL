#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/user/anaconda3/envs/anomalydiffusion/bin/python}"
EXPERIMENT="abcd_rgb_controlnet_visibility_1500_to_1800"
CONFIG="configs/experiments/abcd_rgb_controlnet_visibility_1500_to_1800.yaml"
DATA_ROOT="data_first_test_mvtec"
INIT_DIR="logs/first_test_abcd_small_attention_lora_r4_continue_1297_to_1500/checkpoints"
CONTROL_1500="logs/abcd_rgb_controlnet_continue_395_to_1500/checkpoints/rgb_controlnet_gs-1500.pt"
CONTROL_1800="logs/${EXPERIMENT}/checkpoints/rgb_controlnet_gs-1800.pt"

"$PYTHON_BIN" main.py \
  --base \
    configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml \
    configs/latent-diffusion/anomalydiffusion-4090-native.yaml \
    "$CONFIG" \
  --mvtec_path "$DATA_ROOT" \
  --run_dir_name "$EXPERIMENT" \
  --rgb_control_training \
  --rgb_control_init_checkpoint "$CONTROL_1500" \
  --anomaly_init_checkpoint_dir "$INIT_DIR" \
  --anomaly_init_checkpoint_step 1500 \
  --native_patch_training \
  --seed 23 \
  --scale_lr False \
  --max_steps 300 \
  --train True \
  --no-test True

"$PYTHON_BIN" generate_with_mask.py \
  --config "$CONFIG" \
  --data_root "$DATA_ROOT" \
  --mask_root "$DATA_ROOT/pcb/ground_truth" \
  --sample_name pcb \
  --anomaly_name GE2-C \
  --checkpoint_dir "$INIT_DIR" \
  --rgb_controlnet \
  --rgb_controlnet_path "$CONTROL_1800" \
  --output_root "inference_${EXPERIMENT}_binary_mask_valid20" \
  --num_samples 20 \
  --batch_size 1 \
  --seed 42 \
  --native_patch \
  --structure_match_top_k 5 \
  --match_selection top \
  --normal_candidates_per_mask 1 \
  --max_mask_area_ratio 0.02 \
  --ddim_steps 200 \
  --ddim_eta 0 \
  --full_precision
