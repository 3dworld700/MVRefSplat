#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -lt 4 ]; then
  echo "Usage: bash $0 GS_CHECKPOINT GLOBAL_PATCH_2D_CHECKPOINT SCANNET_ROOT ROBERTA_PATH [Hydra overrides...]"
  exit 2
fi
gs_checkpoint="$1"; referring_checkpoint="$2"; scannet_root="$3"; text_path="$4"
shift 4
export PYTHONPATH="$PWD:$PWD/third_party/vggt-omega${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 \
  --dynamo_backend no scripts/train_mvrefsplat.py \
  --config-name=omega_global_patch_probability_gs_eval \
  "model.gs_checkpoint=$gs_checkpoint" "model.referring_checkpoint=$referring_checkpoint" \
  "model.text_model_name=$text_path" "train_dataset.ScanNet.data_root=$scannet_root" \
  "test_dataset.ScanNet.data_root=$scannet_root" "$@"
