#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -lt 3 ]; then
  echo "Usage: bash $0 FULL_REF_CHECKPOINT SCANNET_ROOT ROBERTA_PATH [Hydra overrides...]" >&2
  echo "   or: bash $0 GS_CHECKPOINT REFERRING_CHECKPOINT SCANNET_ROOT ROBERTA_PATH [Hydra overrides...]" >&2
  exit 2
fi
if [[ $# -eq 3 || "$4" == *=* ]]; then
  checkpoint_overrides=("model.ckpt=$1" "model.gs_checkpoint=null")
  scannet_root="$2"
  text_path="$3"
  shift 3
else
  checkpoint_overrides=("model.gs_checkpoint=$1" "model.referring_checkpoint=$2")
  scannet_root="$3"
  text_path="$4"
  shift 4
fi
export PYTHONPATH="$PWD:$PWD/third_party/vggt-omega${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 \
  --dynamo_backend no scripts/train_mvrefsplat.py \
  --config-name=omega_global_patch_probability_gs_eval \
  "${checkpoint_overrides[@]}" \
  "model.text_model_name=$text_path" "train_dataset.ScanNet.data_root=$scannet_root" \
  "test_dataset.ScanNet.data_root=$scannet_root" "$@"
