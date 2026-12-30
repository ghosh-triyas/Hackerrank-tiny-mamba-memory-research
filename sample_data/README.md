# Tiny Mamba-1 dataset generator

Generates all seven reproducible `SET` / `QUERY` / `NOOP` splits for the Colab assignment, with no external Python dependencies.

## Generate the recommended 7,000-sequence dataset

```bash
python generate_dataset.py --preset assignment --output-dir dataset
```

Counts: 4,000 training + 500 validation + 500 each for ID 128, OOD 256, OOD 512, memory-retention stress 512, overwrite stress 512 = 7,000.

Other presets: `small` (1,000 train, 200 each other split) and `full` (50,000 train, 5,000 each other split).

## Format

The output is gzip-compressed JSONL (`.jsonl.gz`), one JSON object per sequence:

- `events`: triples `["SET"/"QUERY"/"NOOP", key|null, value|null]`.
- `query_targets`: integers 0 (`UNSET`) through 4, or `null` on non-query positions; convert `null` to `-100` for `cross_entropy`.
- `probe_index`: targeted query index for stress splits, else `null`.
- `probe_gap`: timesteps since last assignment of queried key at probe, where applicable.
- `overwrite_count`: the number of deliberate overwrites on the focus key for overwrite stress examples (1, 2, 4, or 8), otherwise `null`.
- `sample_id` and `split`.

The `manifest.json` records split sizes, sequence lengths and seeds. Input token ids can be generated with the included `encode_event` function (0=NOOP, 1..32=SET, 33..40=QUERY). **Labels are never input tokens.**

The gap stress set has one SET of the focus key at timestep 0 and a QUERY at timestep 511, so the maximum timestep difference in a 512-event sequence is **511** (510 intermediate events). All intermediate events affect other keys or are NOOPs.

## Hiring fairness

For take-home submissions, publish the task definition and training/validation splits, but keep the final test labels/seeds private, if possible. Do not use the test splits to tune hyperparameters. A different `--seed-offset` can create independently seeded versions for private review.
