import sys
import torch
import statistics
from torch.utils.data import DataLoader

from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker
from generate_dataset import KEYS, NUM_VALUES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# From diagnose_channel_interference.py's measured output on checkpoints/baseline.pt
SIM_MATRIX = {
    "A": {"A":1.000,"B":0.978,"C":0.972,"D":0.971,"E":0.884,"F":0.970,"G":0.925,"H":0.930},
    "B": {"A":0.978,"B":1.000,"C":0.972,"D":0.987,"E":0.876,"F":0.935,"G":0.956,"H":0.955},
    "C": {"A":0.972,"B":0.972,"C":1.000,"D":0.981,"E":0.858,"F":0.925,"G":0.902,"H":0.973},
    "D": {"A":0.971,"B":0.987,"C":0.981,"D":1.000,"E":0.868,"F":0.927,"G":0.925,"H":0.972},
    "E": {"A":0.884,"B":0.876,"C":0.858,"D":0.868,"E":1.000,"F":0.898,"G":0.910,"H":0.767},
    "F": {"A":0.970,"B":0.935,"C":0.925,"D":0.927,"E":0.898,"F":1.000,"G":0.906,"H":0.856},
    "G": {"A":0.925,"B":0.956,"C":0.902,"D":0.925,"E":0.910,"F":0.906,"G":1.000,"H":0.852},
    "H": {"A":0.930,"B":0.955,"C":0.973,"D":0.972,"E":0.767,"F":0.856,"G":0.852,"H":1.000},
}


def decode_token(token_id):
    if token_id == 0:
        return ("NOOP", None, None)
    if 1 <= token_id <= 32:
        idx = token_id - 1
        key_idx = idx // NUM_VALUES
        val = (idx % NUM_VALUES) + 1
        return ("SET", KEYS[key_idx], val)
    if 33 <= token_id <= 40:
        key_idx = token_id - 33
        return ("QUERY", KEYS[key_idx], None)
    return ("UNK", None, None)


def load_model(checkpoint_path):
    model = StateTracker().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"

    ds = StateTrackingDataset("sample_data/dataset/stress_gap_512.jsonl.gz")
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    model = load_model(checkpoint_path)

    records = []   # (entanglement_score, correct)

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        logits = model(input_ids)
        preds = logits.argmax(dim=-1)

        for i in range(input_ids.size(0)):
            probe_idx = batch["probe_index"][i]
            if probe_idx is None:
                continue

            seq = input_ids[i].tolist()
            focus_kind, focus_key, _ = decode_token(seq[0])
            assert focus_kind == "SET", "expected a SET at position 0 in gap mode"

            sims = []
            for t in range(1, probe_idx):
                kind, key, val = decode_token(seq[t])
                if kind == "SET":
                    sims.append(SIM_MATRIX[focus_key][key])

            if not sims:
                continue

            entanglement_score = sum(sims) / len(sims)
            correct = int(preds[i, probe_idx].item() == targets[i, probe_idx].item())
            records.append((entanglement_score, correct))

    print(f"[{checkpoint_path}]  n sequences analyzed: {len(records)}")

    scores = [s for s, c in records]
    corrects = [c for s, c in records]

    print(f"entanglement score range: {min(scores):.4f} - {max(scores):.4f}  mean: {sum(scores)/len(scores):.4f}")

    median_score = sorted(scores)[len(scores) // 2]
    low_group = [c for s, c in records if s <= median_score]
    high_group = [c for s, c in records if s > median_score]

    print()
    print(f"Low-entanglement half  (score <= {median_score:.4f}): accuracy={sum(low_group)/len(low_group):.3f}  n={len(low_group)}")
    print(f"High-entanglement half (score >  {median_score:.4f}): accuracy={sum(high_group)/len(high_group):.3f}  n={len(high_group)}")

    if len(set(scores)) > 1:
        corr = statistics.correlation(scores, corrects)
        print()
        print(f"Pearson correlation(entanglement_score, correct): {corr:.4f}")


if __name__ == "__main__":
    main()