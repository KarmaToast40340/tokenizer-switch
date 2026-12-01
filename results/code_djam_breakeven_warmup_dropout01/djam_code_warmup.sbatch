#!/bin/bash
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --gres=gpu:nvidia_geforce_rtx_5050:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 04:00:00
#SBATCH -J code_warmup
#SBATCH -o logs/%x_%j.out
# B on code with an embedding warm-up of 1M tokens (15 steps), at 5M, 10M and 50M tokens.
# main 027c243 + logs/warmup.patch (not committed). Same command as djam_code_breakeven.sbatch
# (eval_every=10 at 5M/10M) and djam_code50.sbatch (eval_every=100 at 50M), plus embed_warmup_tokens.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
test -x "$DJAM_PYTHON"
test -f "$DJAM_BASE_MODEL/model.safetensors"
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$DJAM_PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
commit="$(git rev-parse HEAD)+warmup.patch:$(sha256sum logs/warmup.patch | cut -c1-12)"
for budget in 5000000 10000000 50000000; do
  every=10; [ "$budget" = 50000000 ] && every=100
  echo "=== B_warmup1M $budget (eval_every=$every)"
  "$DJAM_PYTHON" -u cluster/text_only.py scripts/train.py configs/train/B_swap_fvt.yaml \
    run_name=B_warmup1M_code_dropout01 embed_warmup_tokens=1000000 domain=code \
    "base_model=$DJAM_BASE_MODEL" old_tokenizer=artifacts/tokenizers/gpt2 old_name=gpt2 \
    new_tokenizer=artifacts/tokenizers/code70_gpt4_32k new_name=code70_gpt4_32k \
    tokens_dir=data/tokens raw_dir=data/raw out=runs/djam_code_warmup \
    token_budget=$budget block_size=1024 micro_batch=1 grad_accum=64 \
    seed=0 data_seed=1234 expected_dropout=0.1 eval_split=validation eval_batch=1 \
    eval_docs=200 eval_every=$every "account=$USER" "commit='$commit'"
done
