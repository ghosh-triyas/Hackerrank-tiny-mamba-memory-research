import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from generate_dataset import KEYS, NUM_VALUES
from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/longctx.pt"
DATA_PATH = "sample_data/dataset/stress_gap_512.jsonl.gz"

# read off the C-direction cosine-similarity matrix for this checkpoint
CLUSTERS = {
    "A": "c1", "C": "c1",
    "D": "c2", "E": "c2", "F": "c2",
    "G": "c3", "H": "c3",
    "B": "c4",
}
cluster_members = defaultdict(list)
for k, c in CLUSTERS.items():
    cluster_members[c].append(k)


def expected_same_cluster_rate(focus_key):
    mates = len(cluster_members[CLUSTERS[focus_key]]) - 1
    return mates / (len(KEYS) - 1)


def decode_set(token_id):
    """SET(key,val) = 1 + key_idx*4 + (val-1), valid for 1<=token_id<=32."""
    key_idx = (token_id - 1) // NUM_VALUES
    val = (token_id - 1) % NUM_VALUES + 1
    return KEYS[key_idx], val


device = torch.device("cpu")
model = StateTracker()
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

ds = StateTrackingDataset(DATA_PATH)
loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)

sanity_total, sanity_match = 0, 0
same_cluster_hits, other_cluster_hits, no_match, total_wrong = 0, 0, 0, 0
expected_total = 0.0

with torch.no_grad():
    for batch in loader:
        input_ids = batch["input_ids"]
        targets = batch["targets"]
        probe_indices = batch["probe_index"]
        probe_gaps = batch["probe_gap"]
        logits = model(input_ids)
        preds = logits.argmax(dim=-1)

        for i in range(input_ids.size(0)):
            if probe_gaps[i] != 511:
                continue
            idx = probe_indices[i]
            true_class = targets[i, idx].item()
            pred_class = preds[i, idx].item()

            current_value = {}
            focus_key = None
            for t in range(idx):
                tok = input_ids[i, t].item()
                if 1 <= tok <= 32:
                    key, val = decode_set(tok)
                    current_value[key] = val
                    if t == 0:
                        focus_key = key

            if focus_key is not None and focus_key in current_value:
                sanity_total += 1
                if true_class == current_value[focus_key]:
                    sanity_match += 1

            if pred_class == true_class:
                continue
            total_wrong += 1
            expected_total += expected_same_cluster_rate(focus_key)

            matched_keys = [k for k, v in current_value.items()
                            if k != focus_key and v == pred_class]
            if not matched_keys:
                no_match += 1
            elif any(CLUSTERS.get(k) == CLUSTERS.get(focus_key) for k in matched_keys):
                same_cluster_hits += 1
            else:
                other_cluster_hits += 1

print(f"[{CKPT}] stress_gap_512, probe_gap=511 only")
print(f"sanity check (true_class == focus key's set value): {sanity_match}/{sanity_total} = {sanity_match/max(sanity_total,1):.3f}")
print("  (should be ~1.0 -- if it isn't, the class<->value convention assumed here is wrong, stop and tell me)")
print()
print(f"total wrong predictions: {total_wrong}")
print(f"  matches a SAME-cluster key's value : {same_cluster_hits}  ({same_cluster_hits/max(total_wrong,1):.3f})  [chance baseline: {expected_total/max(total_wrong,1):.3f}]")
print(f"  matches a DIFFERENT-cluster key's value: {other_cluster_hits}  ({other_cluster_hits/max(total_wrong,1):.3f})")
print(f"  matches no other key's current value: {no_match}  ({no_match/max(total_wrong,1):.3f})")