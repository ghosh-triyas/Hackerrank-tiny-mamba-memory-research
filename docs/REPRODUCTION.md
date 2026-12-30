# Reproduction Instructions

## 1. Environment

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:
```
torch>=2.0
einops
pyyaml
numpy
pandas
matplotlib
pytest
```

Tested with Python 3.12 / 3.13, CPU and CUDA (T4). No GPU is required — see
the CPU fallback note below; the fixed model (10,149 parameters) trains
quickly on CPU, and the Mamba reference implementation this repo vendors
(`model/mamba_minimal.py`) runs its selective scan as a Python loop over the
sequence length, so a small GPU (e.g. Colab's T4) can actually be *slower*
than CPU here due to per-step kernel-launch overhead dominating at this
model size — CPU is a reasonable default, not just a fallback.

All commands below are run from the repository root.

## 2. Generate the dataset

```
python generate_dataset.py --preset assignment --output-dir sample_data/dataset
```

This writes `manifest.json` plus the seven required splits (`train.jsonl.gz`,
`val.jsonl.gz`, `test_id.jsonl.gz`, `test_ood_256.jsonl.gz`,
`test_ood_512.jsonl.gz`, `stress_gap_512.jsonl.gz`,
`stress_overwrite_512.jsonl.gz`) to `sample_data/dataset/`, with the exact
per-split sizes, lengths, and seeds recorded in `SPLITS` at the top of
`generate_dataset.py`. Generation is fully deterministic (seeded per split);
re-running with the same `--seed-offset` reproduces byte-identical output.

To regenerate a smaller dataset for a quick sanity check instead of the full
graded sizes:
```
python generate_dataset.py --preset small --output-dir sample_data/dataset
```

## 3. Run the automated checks (before training anything)

```
pytest -q
```

196 tests, finishes in a few seconds, no dataset files required — these
check the generator's own correctness (oracle correctness, overwrite
correctness, NOOP effect, query-only loss masking, no target leakage),
model causality, and model shapes/finite-outputs/gradients/interface
preservation, independent of any trained checkpoint. Run this first: if
something here fails, training on top of it isn't meaningful.

## 4. Train

Baseline:
```
python train.py
```
Saves `checkpoints/baseline.pt`. Trains for `NUM_EPOCHS=30` at
`batch_size=16`, `lr=0.001`, `AdamW`, seed `0` (see `configs/baseline.yaml`
for the full declarative record of these settings, and the assignment's
suggested starting budget of 200-300 optimizer updates — 30 epochs over
4,000 training examples at batch size 16 is well past that, matching this
repo's own convergence choice rather than stopping at the suggested
minimum).

Adaptive Retention (proposed / ablation) lives in
`scripts/training_variants/train_adaptive_retention.py`. If it takes a
`--lam` argument:
```
python scripts/training_variants/train_adaptive_retention.py --lam 0.05   # proposed  (configs/proposed.yaml)
python scripts/training_variants/train_adaptive_retention.py --lam 0.5    # ablation  (configs/ablation.yaml)
```
If that script instead hardcodes `lam` internally, edit the value directly
per `configs/proposed.yaml` / `configs/ablation.yaml` and re-run once per
value, saving each checkpoint under a distinct name (e.g.
`checkpoints/adaptive_retention_lam0p05.pt`,
`checkpoints/adaptive_retention_lam0p5.pt`) so `evaluate.py` can be pointed
at each independently. The other variants
(`scripts/training_variants/train_longctx.py`,
`scripts/training_variants/train_mlp_head.py`) run the same way.

## 5. Evaluate

```
python evaluate.py checkpoints/baseline.pt
python evaluate.py checkpoints/adaptive_retention_lam0p05.pt
python evaluate.py checkpoints/adaptive_retention_lam0p5.pt
```

Each writes `results/metrics_<checkpoint-stem>.csv` with overall accuracy
per split, accuracy by `probe_gap` (from `stress_gap_512`), and accuracy by
`overwrite_count` (from `stress_overwrite_512`) — the mandatory Part C
metrics.

## 6. CPU fallback (if the full config is impractical on your hardware)

The fixed config (`d_model=32, n_layer=1, d_state=8, expand=2, d_conv=4`,
10,149 parameters) is already small enough to train on CPU in well under a
minute for the `assignment` preset. If it's still impractical on your
machine, the assignment's sanctioned fallback is to shrink the model
explicitly and **label the deviation**:

```python
# CPU fallback -- only if the full config above is impractical on this
# machine. d_model=16, d_state=4 (down from 32 / 8).
StateTracker.backbone = Mamba(ModelArgs(
    d_model=16, n_layer=1, d_state=4, expand=2, d_conv=4, vocab_size=41
))
StateTracker.head = nn.Linear(16, 5)
```

Re-run `pytest -q` after any such change — `test_model.py`'s
`EXPECTED_BASELINE_PARAM_COUNT = 10149` is specific to the full config and
would need updating to match the fallback's actual parameter count.

## 7. Diagnostics and plots (optional, supporting the research report)

`scripts/diagnostics/diagnose_*.py` reproduce the failure-mode measurements
discussed in the report (decay magnitude, content-selectivity, key
interference, readout clustering, etc.); `scripts/plotting/plot_*.py` and
`scripts/plotting/viz.py` regenerate the report's figures from a trained
checkpoint. Each is a standalone script — run individually, e.g.:
```
python scripts/diagnostics/diagnose_decay.py
python scripts/plotting/plot_retention_curve.py
```
These aren't required to reproduce the mandatory Part C metrics (steps 4-5
above cover that); they regenerate the supporting evidence behind the
report's diagnostic sections.

## 8. Notebook (optional, Colab-friendly single-file path)

`notebooks/experiment.ipynb` runs the same pipeline top-to-bottom in one
notebook. Upload `manifest.json` and the seven `*.jsonl.gz` files to
Colab's `/content/` (Runtime → Run all); see the notebook's own Section 1
for details.
