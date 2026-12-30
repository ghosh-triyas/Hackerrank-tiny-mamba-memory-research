# plot_readout_confusion.py
import os
from collections import defaultdict

import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from generate_dataset import KEYS, NUM_VALUES
from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

CKPT = "checkpoints/longctx.pt"
DATA_PATH = "sample_data/dataset/stress_gap_512.jsonl.gz"

CLUSTERS = {"A": "c1", "C": "c1", "D": "c2", "E": "c2", "F": "c2", "G": "c3", "H": "c3", "B": "c4"}
cluster_members = defaultdict(list)
for k, c in CLUSTERS.items():
    cluster_members[c].append(k)


def expected_same_cluster_rate(focus_key):
    mates = len(cluster_members[CLUSTERS[focus_key]]) - 1
    return mates / (len(KEYS) - 1)


def decode_set(token_id):
    key_idx = (token_id - 1) // NUM_VALUES
    val = (token_id - 1) % NUM_VALUES + 1
    return KEYS[key_idx], val


def main():
    os.makedirs("plots", exist_ok=True)
    model = StateTracker()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()

    ds = StateTrackingDataset(DATA_PATH)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)

    same_cluster_hits = other_cluster_hits = no_match = total_wrong = 0
    expected_total = 0.0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"]
            targets = batch["targets"]
            logits = model(input_ids)
            preds = logits.argmax(dim=-1)

            for i in range(input_ids.size(0)):
                if batch["probe_gap"][i] != 511:
                    continue
                idx = batch["probe_index"][i]
                true_class = targets[i, idx].item()
                pred_class = preds[i, idx].item()

                current_value, focus_key = {}, None
                for t in range(idx):
                    tok = input_ids[i, t].item()
                    if 1 <= tok <= 32:
                        key, val = decode_set(tok)
                        current_value[key] = val
                        if t == 0:
                            focus_key = key

                if pred_class == true_class:
                    continue
                total_wrong += 1
                expected_total += expected_same_cluster_rate(focus_key)

                matched_keys = [k for k, v in current_value.items() if k != focus_key and v == pred_class]
                if not matched_keys:
                    no_match += 1
                elif any(CLUSTERS.get(k) == CLUSTERS.get(focus_key) for k in matched_keys):
                    same_cluster_hits += 1
                else:
                    other_cluster_hits += 1

    observed_same = same_cluster_hits / total_wrong
    chance_same = expected_total / total_wrong
    observed_other = other_cluster_hits / total_wrong

    labels = ["Same-cluster\n(observed)", "Same-cluster\n(chance)", "Different-cluster\n(observed)"]
    values = [observed_same, chance_same, observed_other]
    plt.figure(figsize=(6, 5))
    bars = plt.bar(labels, values, color=["tab:blue", "gray", "tab:orange"])
    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
    plt.ylabel("fraction of wrong predictions")
    plt.title(f"Readout-confusion test (n={total_wrong} wrong predictions)")
    plt.ylim(0, max(values) + 0.1)
    plt.tight_layout()
    plt.savefig("plots/readout_confusion.png", dpi=200)
    print("saved plots/readout_confusion.png")
    print(f"observed same-cluster: {observed_same:.3f}, chance: {chance_same:.3f}, different-cluster: {observed_other:.3f}")


if __name__ == "__main__":
    main()