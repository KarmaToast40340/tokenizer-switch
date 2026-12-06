# Final table and figures

One table for all the finished runs, code and Chinese, built from the logs already in
`results/`. Nothing is copied here: `build_final.py` reads each run's `log.jsonl` in its
own folder and writes the files below. The 200M runs are listed as pending; to add them,
put their folders in `RUNS` at the top of the script and run it again.

    python results/final/build_final.py

- `final_tables.md`: the tables, per domain and budget (5M, 10M and 50M on code, 50M on
  Chinese).
- `final_runs.csv`: the same rows with full precision, the family of each run, the step
  where the run is fully on the new tokenizer, and the source folder.
- `final_50m_bpb.png` / `.pdf`: test bpb of every 50M run, one panel per domain.
- `ramp_cost_50m.png` / `.pdf`: bpb above B against the share of training sequences that
  were still in the GPT-2 tokenizer.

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

## Limits

- One seed per run. Differences of a few 1e-4 bpb (B, E rho 0 and B + warm-up on code)
  are not measured differences.
- Equal token budgets are not equal text: B reads 204 MB of code where A reads 115 MB,
  and 220 MB of Chinese where A reads 71 MB. The "Text read" column gives it per run.
- The old-tokenizer share comes from the logged training steps (one step in ten), so it
  is an estimate: 25 % for rho 0.5, where the exact value is 25 %.
- Trainer times are not comparable between domains: code ran on an RTX 5050, Chinese on a
  GTX 1060. The GPU of E-fast is not recorded in its folder.
- The Chinese runs have no rho 0, no C and no small budgets.
- Not in the table: the code variants that were tried and left out of the repository
  (logit mask, random-init E, linked embeddings).
