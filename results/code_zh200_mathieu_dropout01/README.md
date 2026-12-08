# 200M runs (Mathieu): A and B code, A Chinese

Three runs on the NYCU cluster (RTX 5050), 30 November 2026, from commit `027c243`
(trainer unchanged since `6b9db6d`, the commit of the 50M runs). Same protocol as the
corrected 50M runs: micro-batch 1 x accumulation 64, block 1024, dropout 0.1, LR 3e-4,
seeds 0/1234. Only `token_budget=200000000` changes: 3,051 steps x 65,536 tokens.
Launchers: `cluster/mathieu_200m.sbatch` (one run) and `cluster/mathieu_200m_pair.sbatch`
(A and B code share one 2-GPU job, because `dlp_qos` allows one job per user).

| Run | Slurm job | Final test bpb (lower) | 50M test bpb | Trainer hours |
|---|---|---:|---:|---:|
| A code, keep GPT-2 | 849573 (GPU 0) | 0.67149 | 0.72643 | 4.87 |
| B code, FVT swap to `code70_gpt4_32k` | 849573 (GPU 1) | **0.62651** | 0.69981 | 3.78 |
| A Chinese, keep GPT-2 | 849995 | 1.71889 | 1.95665 | 5.14 |

The 50M column comes from `results/code50_djam_corrected_dropout01` and
`results/chinese766353_corrected_dropout01`. Test bpb is the trainer's final evaluation on the
full 1,000-document test set; no separate saved-checkpoint re-evaluation was run yet.
A and B code shared one node, so their trainer hours are not a clean speed comparison.

## Main finding

At 200M the gap between B and A on code widens: 0.045 bpb, against 0.027 at 50M.
On Chinese, A at 200M (1.719) stays above B at 50M (1.693): four times more training with
GPT-2 does not catch up with the tokenizer swap. B and E Chinese at 200M were not run.

## Data

- Code: the 800 MB encoding (`gpt2` 365.5M tokens, `code70_gpt4_32k` 202.3M tokens,
  306,005 documents), sha256 in `data/code200/alignment.json` on the laptop, checked again on
  the cluster after the copy. No document reuse is forced by the budget for either tokenizer.
- Chinese: Wikipedia zh prepared again at 900 MB with Chloé's exact settings
  (`prepare_milestone.py --seed 2026 --shuffle-buffer 1000 --chunk-chars 1000 --n-eval 1000
  --revision b04c8d1c...`, `datasets==3.6.0`, `pyarrow==18.1.0`). Its validation and test
  files have the same sha256 as her 50M corpus, and its first 198,793 training documents are
  exactly her 400 MB training file (sha256 `90c3358e...`). GPT-2 encoding: 634.4M tokens,
  486,892 documents. `wiki_zh_900MB_stats.json` and `wiki_zh_900MB_gpt2.json` hold the counts.
  With `datasets` 5.x the shuffle differs and the splits do not match.

## Differences from the 50M runs

- torch 2.11.0+cu128 (the account's existing environment) instead of 2.7.1;
  transformers 4.49.0 as before. The step-0 evaluation matches the 50M runs to 4 decimals
  (A code 1.2327 vs 1.2329, B code 1.6539 vs 1.6539).
- `account` is `mathieu` and the GPT-2 snapshot path is shortened to `~/` in the configs
  (the cluster login is removed, as in the earlier result folders). Logs are unmodified.

Checkpoints stay outside Git, in `collected/c315551817/{code200,zh200}` on the laptop
(sha256-verified copies of the cluster files).
