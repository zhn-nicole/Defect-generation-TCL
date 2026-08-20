#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/user/anaconda3/envs/anomalydiffusion/bin/python}"
CONFIG="configs/experiments/abcd_rgb_controlnet_visibility_1500_to_1800.yaml"
DATA_ROOT="data_first_test_mvtec"
INIT_DIR="logs/first_test_abcd_small_attention_lora_r4_continue_1297_to_1500/checkpoints"
CONTROL_1800="logs/abcd_rgb_controlnet_visibility_1500_to_1800/checkpoints/rgb_controlnet_gs-1800.pt"
EXISTING_BATCH="generated_d_rgb_controlnet_1800_1500/round_02_seed43/pcb/GE2-C"
OUTPUT_PARENT="generated_d_rgb_controlnet_1800_diverse1500_seed43"

run_batch() {
  local batch_name="$1"
  local target_count="$2"
  shift 2
  local output_root="${OUTPUT_PARENT}/${batch_name}"
  local image_dir="${output_root}/pcb/GE2-C/image"
  local completed=0
  local resume_args=()
  local exclude_dirs=("$@")

  if [[ -d "$image_dir" ]]; then
    completed="$(find "$image_dir" -maxdepth 1 -type f -name '*.png' | wc -l)"
  fi
  if [[ "$completed" -ge "$target_count" ]]; then
    echo "Skipping ${batch_name}: already complete (${completed}/${target_count})."
    return
  fi
  if [[ "$completed" -gt 0 ]]; then
    resume_args+=(--resume_output)
    echo "Resuming ${batch_name} from ${completed}/${target_count}."
  else
    echo "Starting ${batch_name} with seed 43."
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
    --num_samples "$target_count" \
    --batch_size 1 \
    --seed 43 \
    --native_patch \
    --adaptive_crop_sizes 64 128 256 \
    --adaptive_crop_bbox_thresholds 16 48 \
    --structure_match_top_k 5 \
    --match_selection top \
    --normal_candidates_per_mask 1 \
    --global_one_to_one \
    --global_exclude_metadata_dirs "${exclude_dirs[@]}" \
    --max_mask_bbox_side 128 \
    --ddim_steps 200 \
    --ddim_eta 0 \
    --full_precision \
    "${resume_args[@]}"
}

if [[ "$(find "$EXISTING_BATCH/metadata" -maxdepth 1 -type f -name '*.json' | wc -l)" -ne 500 ]]; then
  echo "Existing seed-43 batch is incomplete: $EXISTING_BATCH" >&2
  exit 1
fi

BATCH_02_ROOT="${OUTPUT_PARENT}/batch_02_seed43/pcb/GE2-C"
BATCH_03_ROOT="${OUTPUT_PARENT}/batch_03_seed43/pcb/GE2-C"

run_batch batch_02_seed43 500 \
  "$EXISTING_BATCH/metadata"

if [[ "$(find "$BATCH_02_ROOT/metadata" -maxdepth 1 -type f -name '*.json' | wc -l)" -lt 500 ]]; then
  echo "Second diverse batch is incomplete: $BATCH_02_ROOT" >&2
  exit 1
fi

# The source dataset contains different mask filenames with identical pixel
# content. Generate nine extra candidates (indices 500..508), then let the
# selection script deduplicate by (normal source, mask-content SHA-256).
run_batch batch_03_seed43 509 \
  "$EXISTING_BATCH/metadata" \
  "$BATCH_02_ROOT/metadata"

if [[ "$(find "$BATCH_03_ROOT/metadata" -maxdepth 1 -type f -name '*.json' | wc -l)" -lt 509 ]]; then
  echo "Third diverse batch is incomplete: $BATCH_03_ROOT" >&2
  exit 1
fi

FINAL_METADATA="${OUTPUT_PARENT}/final_1500/pcb/GE2-C/metadata"
if [[ -d "$FINAL_METADATA" ]] \
  && [[ "$(find "$FINAL_METADATA" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 1500 ]]; then
  echo "Skipping final selection: already complete (1500/1500)."
else
  "$PYTHON_BIN" scripts/build_diverse_seed43_final_selection.py
fi
