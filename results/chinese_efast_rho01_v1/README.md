# E-fast Chinese 50M evidence

`E-fast/config.json` (915 bytes) and `E-fast/log.jsonl` (22,395 bytes) are the
downloaded raw files, preserved byte-for-byte. Pruned final test bpb is exactly
**1.7054573602424334**; 762 updates cover **49,938,432 tokens**.
Unpruned new-tokenizer test bpb is 1.7055050883766738.

SHA-256:

- config: `6cf059331db4d9c78e7c69060bc874212c1b5721a7e7ace6a11230be7b990567`
- log: `68d17b30ff387c7c250c19893f4a17313ac072d4dc967febfbb64d6daca7dded`

No checkpoint or tokenizer cache is included. These files verify the trainer
endpoint and protocol, not a new independent checkpoint reevaluation.
[Final comparison and evidence limits](../../docs/chinese50m-final-results.md).
