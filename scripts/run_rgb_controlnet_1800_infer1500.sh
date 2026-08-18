#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/user/anaconda3/envs/anomalydiffusion/bin/python}"
CONFIG="configs/experiments/abcd_rgb_controlnet_visibility_1500_to_1800.yaml"
DATA_ROOT="data_first_test_mvtec"
INIT_DIR="logs/first_test_abcd_small_attention_lora_r4_continue_1297_to_1500/checkpoints"
CONTROL_1800="logs/abcd_rgb_controlnet_visibility_1500_to_1800/checkpoints/rgb_controlnet_gs-1800.pt"
OUTPUT_PARENT="generated_d_rgb_controlnet_1800_1500"

run_round() {
  local round_name="$1"
  local seed="$2"
  local output_root="${OUTPUT_PARENT}/${round_name}_seed${seed}"
  local image_dir="${output_root}/pcb/GE2-C/image"
  local completed=0
  local resume_args=()

  if [[ -d "$image_dir" ]]; then
    completed="$(find "$image_dir" -maxdepth 1 -type f -name '*.png' | wc -l)"
  fi
  if [[ "$completed" -eq 500 ]]; then
    echo "Skipping ${round_name}: already complete (500/500)."
    return
  fi
  if [[ "$completed" -gt 0 ]]; then
    resume_args+=(--resume_output)
    echo "Resuming ${round_name} from ${completed}/500."
  else
    echo "Starting ${round_name} with seed ${seed}."
  fi

  "$PYTHON_BIN" generate_with_mask.py \
    --config "$CONFIG" \
    --data_root "$DATA_ROOT" \
    --mask_root "$DATA_ROOT/pcb/ground_truth" \
    --sample_name pcb \
    --anomaly_name GE2-C \
    --checkpoint_dir "$INIT_DIR" \
    --rgb_controlnet \
    --rgb_controlnet_path "$CONTROL_1800" \
    --output_root "$output_root" \
    --num_samples 500 \
    --batch_size 1 \
    --seed "$seed" \
    --native_patch \
    --adaptive_crop_sizes 64 128 256 \
    --adaptive_crop_bbox_thresholds 16 48 \
    --structure_match_top_k 5 \
    --match_selection top \
    --normal_candidates_per_mask 1 \
    --global_one_to_one \
    --max_mask_bbox_side 128 \
    --ddim_steps 200 \
    --ddim_eta 0 \
    --full_precision \
    "${resume_args[@]}"
}

run_round round_01 42
run_round round_02 43
run_round round_03 44
