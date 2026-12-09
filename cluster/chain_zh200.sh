#!/bin/bash
# Run on the laptop, from the repository root, with the ControlMaster connection open.
# 1. waits until the code 200M job ends;  2. copies its runs and logs to collected/$CLUSTER_USER/;
# 3. checks the copies, then frees the code data and checkpoints on the cluster (10 GiB quota);
# 4. pushes the Chinese 200M GPT-2 encoding and submits A zh 200M.
set -euo pipefail
JOB=${1:?code200 job id}
: "${CLUSTER_USER:?export CLUSTER_USER=<your cluster login>}"
H=$CLUSTER_USER@hpclogin02.cs.nycu.edu.tw
R="ssh -o BatchMode=yes -o ControlPath=/tmp/cm-%r@%h"
remote() { $R "$H" "$@"; }

echo "== waiting for job $JOB"
while remote "squeue -h -j $JOB" | grep -q .; do sleep 300; done
remote "sacct -n -X -j $JOB -o JobID,State,ExitCode,Elapsed"
remote "sacct -n -X -j $JOB -o State" | grep -q COMPLETED || { echo "job $JOB did not complete: stopping, nothing deleted"; exit 1; }

if ! remote "test -d tokenizer-switch/runs/code200"; then echo "runs/code200 already collected and removed; nothing left to do"; exit 0; fi
echo "== copying results"
mkdir -p collected/$CLUSTER_USER
rsync -a -e "$R" "$H:tokenizer-switch/runs/code200" collected/$CLUSTER_USER/
rsync -a -e "$R" "$H:tokenizer-switch/logs/" collected/$CLUSTER_USER/logs/
for d in collected/$CLUSTER_USER/code200/*/; do
  rel=${d#collected/$CLUSTER_USER/}
  local_sum=$(cd "$d" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum)
  remote_sum=$(remote "cd tokenizer-switch/runs/$rel && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum")
  [ "$local_sum" = "$remote_sum" ] || { echo "copy mismatch for $rel: stopping, nothing deleted"; exit 1; }
  echo "   $rel copied and verified"
done

echo "== freeing space on the cluster (code data and copied runs)"
remote "rm -rf tokenizer-switch/runs/code200 tokenizer-switch/data/tokens/code && du -sk ~"

echo "== pushing the Chinese data"
remote "mkdir -p tokenizer-switch/data/tokens/wiki_zh tokenizer-switch/data/raw/wiki_zh"
rsync -a -e "$R" data/zh200/tokens/wiki_zh/ "$H:tokenizer-switch/data/tokens/wiki_zh/"
rsync -a -e "$R" data/zh200/raw/wiki_zh/validation.jsonl data/zh200/raw/wiki_zh/test.jsonl data/zh200/raw/wiki_zh/stats.json "$H:tokenizer-switch/data/raw/wiki_zh/"
rsync -a -e "$R" cluster/mathieu_200m.sbatch "$H:tokenizer-switch/cluster/"
[ "$(remote 'cd tokenizer-switch/data/tokens/wiki_zh && sha256sum gpt2.bin gpt2.idx')" = \
  "$(cd data/zh200/tokens/wiki_zh && sha256sum gpt2.bin gpt2.idx)" ] || { echo "Chinese data copy mismatch: not submitting"; exit 1; }
echo "   Chinese data verified"

echo "== submitting A zh 200M"
remote "cd tokenizer-switch && DOMAIN=wiki_zh sbatch -J A_zh200 cluster/mathieu_200m.sbatch A_keep && squeue -u \$USER"
