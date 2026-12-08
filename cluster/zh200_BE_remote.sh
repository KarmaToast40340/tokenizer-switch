#!/bin/bash
# Runs on the login node (setsid nohup): waits for the 900 MB Chinese corpus prepared in /tmp,
# encodes it with wiki_zh70_gpt4_50k, checks the result against the laptop's sha256, moves it
# into data/tokens/wiki_zh and submits B and E-linear (rho 0.5) zh 200M as one 2-GPU job.
set -euo pipefail
W=/tmp/c315551817_zh
EXPECT=${1:?expected sha256 of wiki_zh70_gpt4_50k.bin}
cd ~/tokenizer-switch
until [ -f $W/raw/wiki_zh/stats.json ]; do sleep 60; done
echo "prepared $(date)"
PYTHONPATH=src:$W/pylib nice ~/envs/lab7/bin/python scripts/encode_corpus.py --source wiki_zh \
  --tokenizer artifacts/tokenizers/wiki_zh70_gpt4_50k --name wiki_zh70_gpt4_50k --raw $W/raw --out $W/tokens
got=$(sha256sum $W/tokens/wiki_zh/wiki_zh70_gpt4_50k.bin | cut -d' ' -f1)
[ "$got" = "$EXPECT" ] || { echo "sha256 mismatch: $got"; exit 1; }
echo "encoded and verified $(date)"
cp $W/tokens/wiki_zh/wiki_zh70_gpt4_50k.bin $W/tokens/wiki_zh/wiki_zh70_gpt4_50k.idx $W/tokens/wiki_zh/wiki_zh70_gpt4_50k.json data/tokens/wiki_zh/
DOMAIN=wiki_zh sbatch -J zh200_BE cluster/mathieu_200m_pair.sbatch B_swap_fvt E_progressive
