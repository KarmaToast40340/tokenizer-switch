#!/bin/bash
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --gres=gpu:nvidia_geforce_rtx_5050:2
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 10:00:00
#SBATCH -J code200_AB
#SBATCH -o logs/%x_%j.out
# dlp_qos allows one job per user, so two 200M runs share one job, one GPU each.
# Each run is cluster/mathieu_200m.sbatch's command (same hyperparameters as the 50M runs).
#   sbatch cluster/mathieu_200m_pair.sbatch A_keep B_swap_fvt
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
first=${1:?first condition}; second=${2:?second condition}
SLURM_SUBMIT_DIR=$PWD CUDA_VISIBLE_DEVICES=0 bash cluster/mathieu_200m.sbatch "$first" > "logs/${first}_200M_${SLURM_JOB_ID}.out" 2>&1 &
p1=$!
SLURM_SUBMIT_DIR=$PWD CUDA_VISIBLE_DEVICES=1 bash cluster/mathieu_200m.sbatch "$second" > "logs/${second}_200M_${SLURM_JOB_ID}.out" 2>&1 &
p2=$!
wait $p1; s1=$?
wait $p2; s2=$?
echo "$first exit $s1, $second exit $s2"
exit $(( s1 || s2 ))
