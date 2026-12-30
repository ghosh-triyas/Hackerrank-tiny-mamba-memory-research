# plot_probe_gap_sweep.py
import os
import csv
import random
import torch
import matplotlib.pyplot as plt

from model.state_tracker import StateTracker  # adjust import if your path differs

NUM_KEYS = 8
NUM_VALUES = 4
QUERY_BASE = 33

# filler token-type proportions, measured earlier from train.jsonl.gz -- keep these
# in sync with whatever's in the report if you ever re-measure them.
P_NOOP = 0.5017
P_SET = 0.3202
P_QUERY = 0.1781

CHECKPOINTS = {
    "Baseline": "checkpoints/baseline.pt",
    "Proposed (lambda=0.05)": "checkpoints/adaptive_retention.pt",
    "Ablation (lambda=0.5)": "checkpoints/adaptive_retention_lam0p5.pt",
    "Length-augmented (longctx)": "checkpoints/longctx.pt",
}

# probe_gap = 0-indexed position of the QUERY token; SET(focus_key) is always at position 0.
# probe_gap=1 means "QUERY immediately after SET" (matches stress_overwrite_512's convention);
# probe_gap=511 matches stress_gap_512's convention -- both are sanity-check anchors below.
PROBE_GAPS = [1, 5, 10, 25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500, 511]
N_PER_GAP = 500


def make_example(probe_gap, rng):
    focus_key = rng.randrange(NUM_KEYS)
    focus_val = rng.randrange(1, NUM_VALUES + 1)
    tokens = [1 + focus_key * NUM_VALUES + (focus_val - 1)]  # SET(focus_key, focus_val), t=0

    other_keys = [k for k in range(NUM_KEYS) if k != focus_key]
    for _ in range(probe_gap - 1):
        r = rng.random()
        if r < P_NOOP:
            tokens.append(0)
        elif r < P_NOOP + P_SET:
            k = rng.choice(other_keys)
            v = rng.randrange(1, NUM_VALUES + 1)
            tokens.append(1 + k * NUM_VALUES + (v - 1))
        else:
            k = rng.choice(other_keys)
            tokens.append(QUERY_BASE + k)

    tokens.append(QUERY_BASE + focus_key)  # QUERY(focus_key) at position probe_gap
    assert len(tokens) == probe_gap + 1
    return tokens, focus_val


def make_batch(probe_gap, n, rng):
    all_tokens, all_targets = [], []
    for _ in range(n):
        tokens, target = make_example(probe_gap, rng)
        all_tokens.append(tokens)
        all_targets.append(target)
    return torch.tensor(all_tokens, dtype=torch.long), torch.tensor(all_targets, dtype=torch.long)


def evaluate_gap(model, probe_gap, n=N_PER_GAP, seed=0):
    # same seed per gap across checkpoints -> all checkpoints see identical examples at that gap
    rng = random.Random(seed * 100000 + probe_gap)
    x, targets = make_batch(probe_gap, n, rng)
    with torch.no_grad():
        logits = model(x)
        preds = logits[:, -1, :].argmax(dim=-1)
    return (preds == targets).float().mean().item()


def main():
    os.makedirs("plots", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    results = {}
    for label, ckpt_path in CHECKPOINTS.items():
        model = StateTracker()
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model.eval()
        results[label] = [evaluate_gap(model, g) for g in PROBE_GAPS]
        print(label, list(zip(PROBE_GAPS, [f"{a:.3f}" for a in results[label]])))

    with open("results/probe_gap_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["probe_gap"] + list(CHECKPOINTS.keys()))
        for i, g in enumerate(PROBE_GAPS):
            writer.writerow([g] + [results[label][i] for label in CHECKPOINTS])

    plt.figure(figsize=(8, 5))
    for label in CHECKPOINTS:
        plt.plot(PROBE_GAPS, results[label], marker="o", label=label)
    plt.axhline(0.25, color="gray", linestyle="--", linewidth=1, label="chance (~0.25)")
    plt.xlabel("SET-to-QUERY delay (probe_gap)")
    plt.ylabel("accuracy")
    plt.title("Accuracy vs. SET-to-QUERY delay, synthetic sweep")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/probe_gap_sweep.png", dpi=200)
    print("saved plots/probe_gap_sweep.png and results/probe_gap_sweep.csv")


if __name__ == "__main__":
    main()