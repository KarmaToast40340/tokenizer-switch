# Chinese 50M final comparison

Small source files already on main provide corrected A/B/E-linear. The new
E-fast config/log provide the rho-0.1 endpoint; no baseline files are duplicated.

`summary.csv` retains exact bpb, actual tokens, trainer hours and byte exposure
at a matched last logged token count. `verification.json` records input/output
hashes and open evidence issues. `test_bpb.{png,pdf}` and
`transition_schedule.{png,pdf}` are CPU-generated publication figures.

Completed E-adaptive config/log/stdout verify pruned bpb **1.7951582401533395**,
all seven teacher checks passing, first all-new update index 572, and zero KD loss.
Its two-update smoke is excluded from quality results. The adaptive endpoint is
worse than E-linear and E-fast in this seed. [Full discussion](../../docs/chinese50m-final-results.md)
distinguishes teacher-guided scheduling from KD and equal-token budgets from equal bytes.
