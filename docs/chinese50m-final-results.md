# Chinese 50M contribution: verified final results

This contribution is selected onto current main; it does not merge the diverged
E-fast branch. The corrected A/B/E results already committed under
`results/chinese766353_corrected_dropout01/` are reused in place. Code-model
results and rho ablations already on main are unchanged.

## Final test bpb

| Condition | Switching rule | Final test bpb ↓ | Trainer hours | Verification |
|---|---|---:|---:|---|
| A | Keep GPT-2 tokenizer | 1.956646544093831 | 9.21704 | Existing checkpoint evaluation + trainer log |
| B | Abrupt FVT swap | **1.6927550811912** | 8.23378 | Existing checkpoint evaluation + trainer log |
| E-linear | Linear ramp, rho 0.5 | 1.7634908576156905 | 11.08322 | Existing pruned checkpoint evaluation + trainer log |
| E-fast | Linear ramp, rho 0.1 | 1.7054573602424334 | 11.07365 | Downloaded config + pruned final trainer log |
| E-adaptive | Teacher-guided validation schedule, **no KD** | 1.7951582401533395 | 11.03053 | Downloaded config + pruned final log + matching stdout |

E-fast lowers observed bpb by **0.0580334973732570 (3.29%)** relative to E-linear,
and remains **0.0127022790512334 (0.75%) above B**. These are one-seed observations,
not significance estimates or evidence of a general progressive-switch advantage.
E-adaptive is **0.0316673825376490 bpb (1.80%) worse than E-linear**, and
**0.0897008799109060 bpb (5.26%) worse than E-fast**. B remains best observed.
All E endpoints above are **after pruning**; E-fast's unpruned new-encoding test
bpb is 1.7055050883766738. Periodic validation is a different measurement.

Every verified run completes **762 updates × 65,536 = 49,938,432 training tokens**
under the historical nominal **50M** label. The project's earlier
“100-epoch-equivalent” wording is a comparison label: these trainers count tokens
and updates, not whole-corpus epochs. The tokenizer candidates were **20 MB pilot
fits**, not the proposed 1 GB study. Dropout is 0.1; model/data seeds are 0/1234.

The downloaded E-fast configuration exactly matches the resolved committed
configuration, and matches corrected E's experimental settings apart from rho
and output/provenance metadata. It uses the same pinned GPT-2 base, selected
`wiki_zh70_gpt4_50k` tokenizer, context 1024, micro-batch 1 × accumulation 64,
optimizer/LR settings, validation split and 200 validation documents every 100 steps.
All 77 logged training events are finite with training mode enabled; all evaluation
events restore training mode, and the final event reports 762 mode checks.
The adaptive run matches the same shared training settings and its declared
adaptive hyperparameters. Its 77 training records and all evaluation/mode checks
also pass; its final record explicitly reports the test split and 49,938,432 tokens.

E-fast's small `config.json` and `log.jsonl` are imported byte-for-byte under
`results/chinese_efast_rho01_v1/E-fast/`; hashes are in the final verification JSON.
No model weights, tokenizer cache, private cluster location or checkpoint path
is needed to reproduce the figures. E-fast has no new independent saved-checkpoint
evaluation or generation benchmark; its inference speed is not inferred from “fast”.
The adaptive config/log/stdout are preserved under `results/chinese_teacher_adaptive_50m/`.
Its unpruned new-tokenizer test bpb is **1.7953318640569438**; pruned score is
**1.7951582401533395**, matching stdout exactly. The user verified Slurm job
**829418**, COMPLETED, exit **0:0**, allocation elapsed **11h30m27s**. Scheduler
accounting is user-reported; it was not fetched independently in this integration.
The trainer's logged interval is **39,709.90535736084 s / 11.03053 h** and is
distinct from allocation elapsed. Trainer times include periodic/final evaluation
and exclude initial evaluation, pruning and saving; adaptive also measures its
teacher before that timer. No adaptive checkpoint reevaluation is claimed.

## Transition schedules

E-linear uses `p_new(s) = min(1, s / (0.5 × 762))`, reaching all-new tokenization
at optimizer update index **381**. E-fast uses rho 0.1 and reaches one at index
**77**. Indices start at zero. The plot is reconstructed from the declared rule
and checked against the logged probabilities.

The teacher-adaptive design uses a frozen pretrained GPT-2 teacher's old-tokenizer
validation bpb, measured once. A check passes when the student's **new-tokenizer,
union-vocabulary validation bpb** is at most `teacher_bpb + 0.05`. Two consecutive
successful 100-step checks add 0.2 to `p_new`. A monotone floor `s / 572` forces
the switch to one by index 572. Step-zero validation does not count toward patience.
The implementation compares validation scores, never final test scores, to choose
the schedule. Replaying all completed-run decisions reproduces every logged
training probability. The teacher bpb is **2.910837206852497**, giving a threshold
of **2.9608372068524966**. Every check passes:

| Completed-step validation event | New-tokenizer validation bpb | p_new after decision | Streak after decision |
|---:|---:|---:|---:|
| 100 | 2.331456848716271 | 0.17482517482517482 | 1 |
| 200 | 2.1568082803475375 | 0.5496503496503496 | 0 |
| 300 | 2.0122865207841265 | 0.5496503496503496 | 1 |
| 400 | 1.9255224519128424 | 0.8993006993006993 | 0 |
| 500 | 1.8628161899352982 | 0.8993006993006993 | 1 |
| 600 | 1.8287084698195735 | 1.0 | 0 |
| 700 | 1.8088150453836247 | 1.0 | 1 |

The effective jumps occur at 200 and 400. The monotone floor takes probability
to one at **update index 572**; the increment at the 600 check is capped at one.
Initial step-zero validation is excluded from patience. These are reconstructed
probabilities checked against real logs, not an interpolation of sparse points.

## Teacher-adaptive negative result is not a KD result

The completed adaptive endpoint is worse than both simple ramps in this single
seed, despite successful training and seven successful teacher checks. This is
the negative result: the chosen validation-driven switching policy did not
improve the target-domain pruned test score at the common token budget.

The arm to analyze is **E-adaptive without knowledge distillation**: the teacher
provides one fixed validation threshold and is then released; student updates use
ordinary next-token cross entropy. There is no teacher KL/soft-target loss and
`kd_weight=0`; every logged `kd_loss` and `kd_boundaries` is zero and total loss
equals CE loss. This is a negative result for that **switching policy**, not
evidence that KD harms quality.
The separate KD smoke failed memory allocation and produced no full quality result.

The logs show that the teacher threshold was already easy to satisfy at the
first check (student 2.33146 versus threshold 2.96084); later checks all passed
too. The criterion therefore did not distinguish later adaptation stages.
Nevertheless, the floor/patience/increment policy switched fully later than
either simple ramp and exposed fewer training bytes at the same token count.
The teacher supplied a scheduling reference rather than Chinese teaching targets.
Those observations are consistent with a weak criterion and insufficient new-
tokenized exposure, but they do not isolate the cause of the quality gap. A
matched-byte control and more seeds would be needed before a causal claim.
No coefficients were retuned against the test results.

## Equal token budgets expose unequal training bytes

Final byte totals are not logged in the original runs. The following comparison
uses the **same logged 49,872,896 training tokens**, at update index 760:

| Condition | Cumulative UTF-8 bytes seen at that matched token count |
|---|---:|
| A | 71,392,837 |
| B | 220,337,004 |
| E-linear | 182,941,686 |
| E-fast | 212,709,568 |
| E-adaptive | 168,509,110 |

E-fast sees **16.27% more bytes than E-linear** at this common point; B sees
about **3.09× A's bytes**. E-adaptive sees **7.89% fewer bytes than E-linear** and
**20.78% fewer than E-fast** at that point. These are cumulative sampled bytes, not unique corpus
coverage, final-byte totals, full corpus passes or equal compute measurements.
The sampler draws document starts with replacement. Matching document draws
still yields different text spans because new-tokenizer sequences represent more
Chinese bytes within the same 1024 target tokens. Earlier switching can therefore
improve quality partly through greater text exposure and longer byte context.
This study measures performance under equal token budgets; it does not isolate
an intrinsic schedule benefit at matched bytes, unique documents or wall time.

## Figures, reproduction and review

- [Final test-bpb comparison](../results/chinese50m_final/test_bpb.png)
  ([PDF](../results/chinese50m_final/test_bpb.pdf)).
- [Transition schedule comparison](../results/chinese50m_final/transition_schedule.png)
  ([PDF](../results/chinese50m_final/transition_schedule.pdf)).
- [Exact summary CSV](../results/chinese50m_final/summary.csv) and
  [verification/hashes](../results/chinese50m_final/verification.json).

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/tokenizer-switch-mpl \
  python scripts/summarize_chinese50m.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false pytest -q
```

The figures are generated from small measured files on CPU. Existing experiment
outputs are not rewritten. The PR is prepared for teammate review; no GPU job is
launched and no automatic merge is requested. Checkpoint identity/independent
reevaluation for the two new arms, multiple seeds and matched-byte controls remain
limits of this result.
