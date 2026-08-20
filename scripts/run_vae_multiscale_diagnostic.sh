#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON_BIN:-/home/user/anaconda3/envs/anomalydiffusion/bin/python}"

"$PYTHON_BIN" diagnose_vae_multiscale.py \
  --data_root data_act_50x_mvtec_exact \
  --sample_name pcb \
  --anomaly_name GE2-C \
  --crop_sizes 64 128 256 \
  --network_size 256 \
  --visual_samples 24 \
  --output_root vae_multiscale_diagnostics_act50
