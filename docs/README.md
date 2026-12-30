# Long-Horizon State Tracking in a Compact Selective SSM

HackerRank take-home assignment (Deep Learning Research Engineer) — a fixed,
tiny (10,149-parameter) Mamba-1 trained to track SET/QUERY/NOOP key-value
state over sequences up to length 512.

## Repository layout

```
generate_dataset.py          reproducible dataset generator (see Reproduction below)
train.py                     trains StateTracker, saves checkpoints/baseline.pt
evaluate.py                  evaluates a checkpoint across all 7 splits, writes results/metrics_*.csv
data/
  dataset.py                 StateTrackingDataset + collate_batch
model/
  mamba_minimal.py           vendored johnma2006/mamba-minimal backbone (Apache-2.0), unmodified
  state_tracker.py           StateTracker -- Part A2 starter architecture (10,149 params)
  explicit_memory.py         StateTrackerExplicitMemory -- Part B modification (explicit,
                              deterministic per-key memory channel; see Part B note below)
configs/
  baseline.yaml               \_ declarative hyperparameter record for each of the
  proposed.yaml                | three required Part C runs (baseline / proposed /
  ablation.yaml                / ablation) -- see the note in Running below
tests/
  test_dataset.py             oracle correctness, overwrite correctness, NOOP effect,
                               query-only loss masking, no target leakage
  test_causality.py           earlier outputs don't depend on later inputs
  test_model.py                valid shapes, finite outputs, non-trivial gradients,
                               correct interfaces for the Part B modification
scripts/
  training_variants/          train_adaptive_retention.py (Adaptive Retention, lam sweep),
                               train_longctx.py (length-augmented training),
                               train_mlp_head.py (MLP task-head variant)
  diagnostics/                diagnose_*.py -- targeted failure-mode diagnostics (channel
                               interference, decay, gap leakage, key interference,
                               readout confusion/direction, ...)
  plotting/                   plot_*.py, viz.py -- figure generation for the research report
  utils/                      count.py, test_loading.py, augment_training_data.py --
                               small standalone sanity/utility scripts
notebooks/
  experiment.ipynb            Colab-runnable version of the full pipeline
docs/
  README.md                   this file
  REPRODUCTION.md              setup, environment, full run instructions, CPU note
  research_report.pdf          the written report (hypotheses, method, findings, limitations)
checkpoints/, results/        trained weights and metrics (generated, not checked in raw)
sample_data/dataset/          a locally generated copy of the dataset (not the graded one)
```

## Upstream attribution

This repository builds on [johnma2006/mamba-minimal](https://github.com/johnma2006/mamba-minimal)
(Apache-2.0), vendored unmodified at `model/mamba_minimal.py`. The Mamba-1
architecture (`Mamba`, `ModelArgs`, `MambaBlock`, and the sequential
selective-scan `selective_scan`) is entirely from that repository; nothing
in it was changed. Everything else in this repository -- the dataset
generator, the task head (`StateTracker`), the Part B modification
(`StateTrackerExplicitMemory` / Adaptive Retention), the data loader, the
training/evaluation scripts, the test suite, the configs, and the research
report -- is original work written for this assignment.

## Change summary (relative to upstream mamba-minimal)

| Path | Change |
|---|---|
| `model/mamba_minimal.py` | Vendored unmodified from upstream (Apache-2.0). |
| `model/state_tracker.py` | New. Wraps the upstream `Mamba` backbone with a 5-class linear head -- the Part A2 starter architecture given in the assignment spec. |
| `model/explicit_memory.py` | New. A Part B modification: adds a deterministic, non-learned per-key memory channel on top of the unmodified backbone. |
| `scripts/training_variants/train_adaptive_retention.py` | New. The Part B modification actually compared in the research report: trains the *unmodified* backbone with an auxiliary loss via a forward hook on `dt_proj`/`A_log`, adding zero parameters. |
| `data/dataset.py`, `generate_dataset.py` | New. Synthetic SET/QUERY/NOOP dataset generator and `StateTrackingDataset`/`collate_batch` loader, per the assignment's token and split spec. |
| `train.py`, `evaluate.py` | New. Training loop and multi-split evaluation harness. |
| `tests/` | New. 196 tests covering oracle correctness, causality, shapes/gradients, and interface preservation after the Part B modification -- including a real bug the tests caught (see the Part B note below). |
| `configs/*.yaml` | New. Declarative hyperparameter records for the baseline / proposed / ablation runs. |

Nothing in the upstream Mamba backbone itself was modified; all SSM
mechanics (`selective_scan`, the ∆/B/C computation) are upstream code, used
as-is per the assignment instructions.

## Part B: which modification is "the" submission?

Two modification experiments live in `model/`:

- **`explicit_memory.py` (`StateTrackerExplicitMemory`)** — adds a small,
  deterministic, non-learned per-key memory channel (`compute_queried_value`,
  a cumulative last-write-wins scan) concatenated into the representation
  before a widened head. This *does* add parameters (value_embed + a wider
  head).
- **Adaptive Retention** (`scripts/training_variants/train_adaptive_retention.py`)
  — trains the *unmodified* `StateTracker` with an auxiliary loss term read
  off the backbone's own `dt_proj`/`A_log` via a forward hook, nudging the
  state transition toward identity at genuine NOOP positions. This adds
  **zero** parameters, which is what makes `lam=0` a clean ablation (see
  `configs/ablation.yaml`).

`configs/{baseline,proposed,ablation}.yaml` document the Adaptive Retention
run family (λ = 0 / 0.05 / 0.5), matching the research report's Part B/C
structure. `tests/test_causality.py` and `tests/test_model.py` cover
`StateTrackerExplicitMemory` as well, since it's a concrete modified
architecture with its own interface-preservation question to check — but if
Adaptive Retention is the one write-up actually scores, treat
`explicit_memory.py` as a secondary exploration, not the graded Part B.

**One thing the tests caught while writing them:**
`StateTrackerExplicitMemory.__init__` does `self.backbone_model =
StateTracker()`, which constructs a full `StateTracker` — including its own
`Linear(32, 5)` head. `forward()` only ever reads `backbone_model.backbone`;
`backbone_model.head` is never called. Its 165 parameters (32×5 + 5) show up
in `sum(p.numel() for p in model.parameters())` but can never receive a
gradient or do anything. Harmless at this scale, but if a parameter count
for this model is reported anywhere, it's worth knowing 165 of them are
inert. (`tests/test_model.py::test_explicit_memory_has_an_unused_inner_head`
documents this.)

## Running

```
pip install -r requirements.txt
pytest -q                          # 196 tests, no data files needed, ~5s
python generate_dataset.py --preset assignment --output-dir sample_data/dataset
python train.py                    # -> checkpoints/baseline.pt
python evaluate.py checkpoints/baseline.pt   # -> results/metrics_baseline.csv
```

All commands run from the repo root. `scripts/` entries are run the same way,
e.g. `python scripts/training_variants/train_adaptive_retention.py`.

`configs/*.yaml` are declarative records of each run's exact settings (for
the report's "hyperparameters, training procedure" requirement) rather than
files `train.py` parses with a `--config` flag today — `train.py` as given
hardcodes the baseline settings directly. If you want `train.py` /
`train_adaptive_retention.py` to actually read these YAML files, that's a
small follow-up (argparse + a `yaml.safe_load`), not included here since it
would mean editing scripts you already have working.

See `docs/REPRODUCTION.md` for full setup, environment, and the CPU fallback.

## AI tools disclosure

Claude (Anthropic) was used as a coding assistant on parts of this
assignment, including building `notebooks/experiment.ipynb` and writing the
automated test suite in `tests/` (against my own `generate_dataset.py`,
`model/`, `train.py`, and `evaluate.py`). I also used it for help with
writing and phrasing parts of the documentation and the research report's
prose, since English is not my strongest language — the wording of some
explanations had AI assistance, but the research itself did not: the
dataset generator, the model architecture, the modification design
(Adaptive Retention / explicit memory), and every experiment, result, and
conclusion in the research report are my own work. The study — designing
the hypotheses, running the training and diagnostics, and interpreting the
results — was carried out by me.
