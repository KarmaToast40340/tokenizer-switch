# Code: break-even budget of the FVT swap, and an embedding warm-up

Code domain; dropout 0.1; tokenizer `code70_gpt4_32k`; one seed

Seven runs on Djam's account, 19 November 2026, RTX 5050. The protocol is the one of
`results/code50_djam_corrected_dropout01` (micro-batch 1 x accumulation 64, 65,536 tokens
per step, seeds 0/1234, test bpb on the 1,000 test documents), with two questions:

1. Break-even: from which budget does B (FVT swap) beat A (keep GPT-2)? A and B at 5M and
   10M tokens, from commit `6b9db6d`, job 829060 (`djam_code_breakeven.sbatch`). Each run
   is a full run at that budget (warm-up and cosine decay included), not a checkpoint of
   the 50M run.
2. Embedding warm-up (innovation n°4 of the plan): B where only the embedding matrix (tied
   to the output head) trains for the first 1M tokens (15 steps), then the whole model.
   At 5M, 10M and 50M tokens, from `027c243` plus the warm-up code of this branch, job
   830148 (`djam_code_warmup.sbatch`). The option is `embed_warmup_tokens` (0 by default,
   so other runs do not change).

The 50M A and B rows are the runs of `results/code50_djam_corrected_dropout01`.

| Budget | A keep GPT-2 | B FVT swap | B + warm-up | B minus A |
|---|---:|---:|---:|---:|
| 5M | **0.83801** | 0.92922 | 0.94803 | +0.091 |
| 10M | **0.79832** | 0.83319 | 0.84179 | +0.035 |
| 50M | 0.72643 | **0.69981** | 0.70049 | -0.027 |

Test bpb, lower is better.

## Main findings

- B only beats A between 10M and 50M tokens. A linear interpolation of the gap in
  log(budget) puts the crossing near 25M tokens; this is a rough estimate from three
  points and one seed. Inside the 50M runs, the validation curves of A and B cross much
  earlier (between 6.5M and 13M tokens), because both are still at a high learning rate
  there; a run that ends at that budget decays its learning rate, and A gains more from it.
- At equal budget, B reads about 1.8 times more text than A (19.0 MB against 10.8 MB at
  5M), and is about 35 % faster per step (32k against 50k vocabulary). Below 10M tokens,
  this does not make up for the FVT start (1.654 bpb at step 0, against 1.233 for A).
- The warm-up makes B worse at 5M and 10M and changes nothing at 50M (+0.0007). The gap
  opens during the warm-up itself: at 5M, validation bpb after 10 steps is 1.443 with the
  warm-up against 1.221 without. Training the whole model adapts faster to the new
  tokenizer than training the embeddings alone, and the 15 steps are not recovered.
  Like the rho ablation, this points the same way: what delays full training on the new
  tokenizer costs bpb.

## What was checked

- Both jobs ended `COMPLETED / 0:0`; every log has one `final_eval` on the test set and
  one training-mode check per step.
- Each warm-up log has `embed_warmup_done` at step 15, and the job log prints
  `[embed warm-up] 15 steps, 147 parameter tensors frozen` for each run.
- The tests of `tests/test_warmup.py` check that frozen parameters do not move, that the
  tied head follows the embeddings, that everything trains again after the warm-up, and
  run `scripts/train.py` end to end with the option (A is refused).
- The checkpoints were copied off the cluster with matching SHA-256, then deleted; they
  are not in this folder and were not re-evaluated by a separate job.

## Limits

- One seed per point, no confidence interval. The 0.0007 bpb between B and B + warm-up
  at 50M is not a measured difference.
- One warm-up length (1M tokens) and one choice of trained parameters (embeddings only).
  The warm-up takes 20 % of the 5M run and 2 % of the 50M run.
- The break-even point is for code only. The Chinese runs have no 5M/10M budgets; given
  the larger gain of B there (0.26 bpb at 50M), the crossing should come earlier.

## Files

- `breakeven/` (A and B at 5M and 10M) and `warmup/` (B + warm-up at 5M, 10M and 50M):
  each run's `config.json` and `log.jsonl`. The logs are unmodified. In the configs, the
  cluster login was removed from `base_model` (home path replaced by `~`) and `account`
  (set to `djam`), because this repository is public.
- `runs.csv`: output of `scripts/collect_results.py` on these runs and the 50M A and B.
- `breakeven_warmup.png` / `.pdf`, made by `plot_breakeven.py`.
- The two job scripts.
