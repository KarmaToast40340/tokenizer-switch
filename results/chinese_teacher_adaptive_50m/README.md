# Completed teacher-adaptive Chinese 50M result (without KD)

Original downloaded config/log/stdout from job **829418** are preserved here.
The user verified COMPLETED / exit 0:0 / allocation elapsed 11h30m27s;
`provenance.json` distinguishes that report from local checks.

The local evidence verifies 762 × 65,536 = **49,938,432 tokens**, final test split,
unpruned new-tokenizer bpb **1.7953318640569438** and pruned test bpb
**1.7951582401533395**, with exact stdout/log agreement. Trainer `wall_s` is
39,709.90535736084 (**11.030529265933566 h**), distinct from scheduler elapsed.
All logged training/evaluation mode checks pass. `kd_weight=0`, `kd_loss=0`,
`kd_boundaries=0`, and total loss equals ordinary CE.

Teacher validation bpb is 2.910837206852497; threshold is 2.9608372068524966.
Every validation check at steps 100–700 passes. Replaying floor/patience/increment
reproduces every probability and reaches one at update index **572**. This
scheduling policy has worse pruned test bpb than E-linear and E-fast in one seed;
it is not a negative result for knowledge distillation.

No training implementation, checkpoint, cache or private cluster location is
imported. [Comparison, hashes and limitations](../../docs/chinese50m-final-results.md).
