# Final table and figures

One table for all the finished runs, code and Chinese, built from the logs already in
`results/`. Nothing is copied here: `build_final.py` reads each run's `log.jsonl` in its
own folder and writes the files below. To add a run, put its folder in `RUNS` at the top
of the script and run it again.

    python results/final/build_final.py

- `final_tables.md`: the tables, per domain and budget (5M, 10M, 50M and 200M on code,
  50M and 200M on Chinese).
- `final_runs.csv`: the same rows with full precision, the family of each run, the step
  where the run is fully on the new tokenizer, and the source folder.
- `final_50m_bpb.png` / `.pdf`: test bpb of every 50M run, one panel per domain.
- `ramp_cost_50m.png` / `.pdf`: bpb above B against the share of training sequences that
  were still in the GPT-2 tokenizer.
- `budget_scaling.png` / `.pdf`: test bpb against the token budget, for A, B and E rho 0.5
  where the run exists at two budgets or more.

## What the 50M runs show

- B (abrupt FVT swap) is the best run in both domains: 0.6998 bpb on code (A 0.7264) and
  1.6928 on Chinese (A 1.9566). The gain over A is ten times larger on Chinese (0.264
  against 0.027), where GPT-2's tokenizer compresses badly.
- No variant of E beats B. The cost grows with the share of training left on the old
  tokenizer, on both domains and for the linear ramps as well as the teacher-adaptive
  one (which ends up the slowest Chinese ramp: fully switched by logged step 580 of 762, against
  390 for rho 0.5). E rho 0 on code, which has no ramp, is 0.0003 away from B.
- The initialisation matters much more than the schedule: C (random new rows) is 0.085
  above B on code.
- On code, B only beats A above 10M tokens, and the embedding warm-up does not move that
  point (see `results/code_djam_breakeven_warmup_dropout01`).

## What the 200M runs add

The five 200M runs come from `results/code_zh200_mathieu_dropout01` (A and B on code; A, B
and E rho 0.5 on Chinese).

- B keeps its lead and the gap to A widens: 0.045 bpb on code (0.027 at 50M) and 0.282 on
  Chinese (0.264 at 50M).
- On Chinese, A at 200M (1.7189) is still above B at 50M (1.6928): four times more
  training with GPT-2's tokenizer does not catch up with the swap.
- E rho 0.5 on Chinese stays between A and B: 0.060 above B, against 0.071 at 50M. The
  larger budget hardly reduces the cost of the ramp.

## Limits

- One seed per run. Differences of a few 1e-4 bpb (B, E rho 0 and B + warm-up on code)
  are not measured differences.
- Equal token budgets are not equal text: at 50M, B reads 204 MB of code where A reads
  115 MB, and 220 MB of Chinese where A reads 71 MB (816 against 459 MB and 853 against
  288 MB at 200M). The "Text read" column gives it per run.
- The old-tokenizer share comes from the logged training steps (one step in ten), so it
  is an estimate: 25 % for rho 0.5, where the exact value is 25 %.
- Trainer times are not comparable between domains at 50M: code ran on an RTX 5050,
  Chinese on a GTX 1060. The GPU of E-fast is not recorded in its folder. At 200M, A and B
  on code shared one two-GPU job, and so did B and E on Chinese.
- The 200M runs used torch 2.11.0 instead of 2.7.1 (see their README; the step-0
  evaluation matches the 50M runs to 4 decimals).
- The Chinese runs have no rho 0, no C and no small budgets. Code has no E at 200M.
- Not in the table: the code variants that were tried and left out of the repository
  (logit mask, random-init E, linked embeddings).
