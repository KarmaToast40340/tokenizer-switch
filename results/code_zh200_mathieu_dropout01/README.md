# 200M runs (Mathieu): A and B code, A, B and E Chinese

Five runs on the NYCU cluster (RTX 5050), 30 November and 8 December 2026, from commit `027c243`
(trainer unchanged since `6b9db6d`, the commit of the 50M runs). Same protocol as the
corrected 50M runs: micro-batch 1 x accumulation 64, block 1024, dropout 0.1, LR 3e-4,
seeds 0/1234. Only `token_budget=200000000` changes: 3,051 steps x 65,536 tokens.
Launchers: `cluster/mathieu_200m.sbatch` (one run) and `cluster/mathieu_200m_pair.sbatch`
(A and B code, then B and E Chinese, share one 2-GPU job each, because `dlp_qos` allows one job
per user).

| Run | Slurm job | Final test bpb (lower) | 50M test bpb | Trainer hours |
|---|---|---:|---:|---:|
| A code, keep GPT-2 | 849573 (GPU 0) | 0.67149 | 0.72643 | 4.87 |
| B code, FVT swap to `code70_gpt4_32k` | 849573 (GPU 1) | **0.62651** | 0.69981 | 3.78 |
| A Chinese, keep GPT-2 | 849995 | 1.71889 | 1.95665 | 5.14 |
| B Chinese, FVT swap to `wiki_zh70_gpt4_50k` | 864891 (GPU 0) | **1.43642** | 1.69276 | 4.38 |
| E-linear Chinese, rho 0.5, pruned | 864891 (GPU 1) | 1.49621 | 1.76349 | 6.56 |

The 50M column comes from `results/code50_djam_corrected_dropout01` and
`results/chinese766353_corrected_dropout01`. Test bpb is the trainer's final evaluation on the
full 1,000-document test set; no separate saved-checkpoint re-evaluation was run yet.
Runs that shared a node (A/B code, B/E Chinese) do not give a clean speed comparison.
E's score is after pruning to the new vocabulary (1.49624 before pruning; old-tokenizer bpb 2.3232).

## Main finding

At 200M the gap between B and A on code widens: 0.045 bpb, against 0.027 at 50M.
On Chinese, A at 200M (1.719) stays above B at 50M (1.693): four times more training with
GPT-2 does not catch up with the tokenizer swap. B Chinese gains the most from the larger
budget (1.693 to 1.436), so the gap between B and A on Chinese grows from 0.264 to 0.282 bpb.
E-linear (rho 0.5) stays between A and B at 200M, as at 50M: 0.060 bpb above B (0.071 at 50M).
The larger budget narrows the gap only slightly; the linear ramp still does not catch up with B.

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

Checkpoints stay outside Git, in `collected/<cluster login>/{code200,zh200}` on the laptop
(sha256-verified copies of the cluster files).

## B and E Chinese (8 December)

- Tokenizer: `wiki_zh70_gpt4_50k` was not in the repository, so it was fitted again from Chloé's
  exact inputs (the 400 MB zh prefix above and the 20 MB `wiki_en` pilot, sha256 `ff0fd341...`,
  `tokenizers==0.21.4`). Its `tokenizer.json` has the sha256 recorded in
  `results/chinese/manifest.json` (`6f23989f...`): it is the same tokenizer.
- Encoding of the 900 MB corpus: 214.1M tokens (`wiki_zh70_gpt4_50k.bin` sha256 `ab0894a3...`).
  The first 198,793 documents hold 91,679,979 tokens with the new tokenizer and 283,162,335
  with GPT-2, the counts of Chloé's 50M encodings.
- Job 864891 ends `FAILED 1:0` only because the 10 GiB quota was full when E saved its
  checkpoint: E's final and pruned scores were logged before the save, and its
  `model.safetensors` was written completely (148 finite tensors, 50,000 x 768 embedding);
  only the copy of `tokenizer.json` failed (see `logs/E_progressive_200M_864891.out`). The
  laptop copy of E's checkpoint got that file from `artifacts/tokenizers/wiki_zh70_gpt4_50k`.
- In the `.out` logs the cluster home path is shortened to `~/`; nothing else is changed.
