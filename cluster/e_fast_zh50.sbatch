#!/bin/bash
# Preparation only: submit manually AFTER Lab 6 releases the GPU.
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH -N 1
#SBATCH --gres=gpu:nvidia_geforce_gtx_1060_6gb:1
#SBATCH --nodelist=cmpt054
#SBATCH -c 4
#SBATCH --mem=6G
#SBATCH -t 16:00:00
#SBATCH -J zh50_Efast_rho01
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if (( $# )); then
  printf '%s\n' 'This launcher takes no arguments; use the reviewed E-fast config.' >&2
  exit 64
fi
if [[ -e runs/chinese_efast_rho01_v1/E_fast_zh_rho01_dropout01_50M ]]; then
  printf '%s\n' 'Preserving existing E-fast output; no resume or overwrite.' >&2
  exit 1
fi
git diff --quiet
git diff --cached --quiet
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$PWD/data/hf-cache"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
exec "${PROJECT_PYTHON:-/opt/conda/miniconda3/envs/DL_HW/bin/python}" -u \
  cluster/text_only.py scripts/train.py configs/train/E_fast_zh.yaml
