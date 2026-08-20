#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/user/anaconda3/envs/anomalydiffusion/bin/python}"
EXPERIMENT="abcd_rgb_controlnet_hardmask_detail_1800_to_2800"
CONFIG="configs/experiments/${EXPERIMENT}.yaml"
DATA_ROOT="data_first_test_mvtec"
INIT_DIR="logs/first_test_abcd_small_attention_lora_r4_continue_1297_to_1500/checkpoints"
CHECKPOINT_DIR="logs/${EXPERIMENT}/checkpoints"
INITIAL_CONTROL="logs/abcd_rgb_controlnet_visibility_1500_to_1800/checkpoints/rgb_controlnet_gs-1800.pt"
TARGET_STEP=2800
OUTPUT_ROOT="inference_${EXPERIMENT}_global200_hardmask_fp32"

latest_step() {
  local latest
  latest="$({
    find "$CHECKPOINT_DIR" -maxdepth 1 -type f -name 'rgb_controlnet_gs-*.pt' -printf '%f\n' 2>/dev/null || true
  } | sed -n 's/^rgb_controlnet_gs-\([0-9][0-9]*\)\.pt$/\1/p' | sort -n | tail -1)"
  printf '%s\n' "${latest:-1800}"
}

attempt=0
while true; do
  current_step="$(latest_step)"
  if (( current_step >= TARGET_STEP )); then
    break
  fi
  remaining=$((TARGET_STEP - current_step))
  if (( current_step == 1800 )); then
    control_path="$INITIAL_CONTROL"
  else
    control_path="$CHECKPOINT_DIR/rgb_controlnet_gs-${current_step}.pt"
  fi
  attempt=$((attempt + 1))
  echo "[supervisor] training attempt=${attempt} current=${current_step} remaining=${remaining} checkpoint=${control_path}"
  "$PYTHON_BIN" main.py \
    --base \
      configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml \
      configs/latent-diffusion/anomalydiffusion-4090-native.yaml \
      "$CONFIG" \
    --mvtec_path "$DATA_ROOT" \
    --run_dir_name "$EXPERIMENT" \
    --rgb_control_training \
    --rgb_control_init_checkpoint "$control_path" \
    --anomaly_init_checkpoint_dir "$INIT_DIR" \
    --anomaly_init_checkpoint_step 1500 \
    --native_patch_training \
    --seed 23 \
    --scale_lr False \
    --max_steps "$remaining" \
    --train True \
    --no-test True \
    "model.params.training_step_offset=${current_step}"
  status=$?
  new_step="$(latest_step)"
  echo "[supervisor] training exit=${status} checkpoint_progress=${current_step}->${new_step}"
  sleep 5
done

FINAL_CONTROL="$CHECKPOINT_DIR/rgb_controlnet_gs-${TARGET_STEP}.pt"
attempt=0
while true; do
  attempt=$((attempt + 1))
  echo "[supervisor] inference attempt=${attempt} checkpoint=${FINAL_CONTROL}"
  "$PYTHON_BIN" generate_with_mask.py \
    --config "$CONFIG" \
    --data_root "$DATA_ROOT" \
    --mask_root "$DATA_ROOT/pcb/ground_truth" \
    --sample_name pcb \
    --anomaly_name GE2-C \
    --checkpoint_dir "$INIT_DIR" \
    --rgb_controlnet \
    --rgb_controlnet_path "$FINAL_CONTROL" \
    --output_root "$OUTPUT_ROOT" \
    --num_samples 200 \
    --batch_size 1 \
    --seed 42 \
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
    --resume_output
  status=$?
  completed="$(find "$OUTPUT_ROOT/pcb/GE2-C/metadata" -maxdepth 1 -type f -name '*.json' 2>/dev/null | wc -l)"
  echo "[supervisor] inference exit=${status} completed=${completed}/200"
  if (( status == 0 && completed >= 200 )); then
    break
  fi
  sleep 5
done

echo "[supervisor] complete checkpoint=${FINAL_CONTROL} output=${OUTPUT_ROOT}/pcb/GE2-C"
