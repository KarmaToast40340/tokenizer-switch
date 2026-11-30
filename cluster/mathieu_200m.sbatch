#!/bin/bash
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --gres=gpu:nvidia_geforce_rtx_5050:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 08:00:00
#SBATCH -J code200
#SBATCH -o logs/%x_%j.out
# 200M runs on Mathieu's account: same hyperparameters as cluster/djam_code50.sbatch,
# only token_budget (200M) and out change. Usage:
#   sbatch -J A_code200 cluster/mathieu_200m.sbatch A_keep [extra key=value ...]
#   sbatch -J B_code200 cluster/mathieu_200m.sbatch B_swap_fvt
#   DOMAIN=wiki_zh sbatch -J A_zh200 cluster/mathieu_200m.sbatch A_keep
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/envs/lab7/bin/python                 # torch cu128 (works on the RTX 5050)
EXTRA=$HOME/envs/toksw-extra                  # transformers 4.49.0, tokenizers 0.21.0, huggingface_hub 0.36.2
BASE=$HOME/.cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
test -f "$BASE/model.safetensors"
condition=${1:?Supply A_keep, B_swap_fvt, C_swap_random or E_progressive}; shift
case "$condition" in A_keep|B_swap_fvt|C_swap_random|E_progressive) ;; *) echo 'Unsupported condition' >&2; exit 1;; esac
DOMAIN=${DOMAIN:-code}
case "$DOMAIN" in
  code) NEW=code70_gpt4_32k; TAG=code ;;
  wiki_zh) NEW=wiki_zh70_gpt4_50k; TAG=zh ;;   # A keep never loads the new tokenizer
  *) echo 'Unsupported DOMAIN' >&2; exit 1 ;;
esac
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=src:$EXTRA PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" -c 'import torch, transformers; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())'
exec "$PY" -u cluster/text_only.py scripts/train.py "configs/train/$condition.yaml" \
  "run_name=${condition}_${TAG}_200M_dropout01" "domain=$DOMAIN" \
  "base_model=$BASE" old_tokenizer=artifacts/tokenizers/gpt2 old_name=gpt2 \
  "new_tokenizer=artifacts/tokenizers/$NEW" "new_name=$NEW" \
  tokens_dir=data/tokens raw_dir=data/raw "out=runs/${TAG}200" \
  token_budget=200000000 block_size=1024 micro_batch=1 grad_accum=64 \
  seed=0 data_seed=1234 expected_dropout=0.1 eval_split=validation eval_batch=1 \
  eval_docs=200 eval_every=100 "account=$USER" "commit='$(git rev-parse HEAD)'" "$@"
