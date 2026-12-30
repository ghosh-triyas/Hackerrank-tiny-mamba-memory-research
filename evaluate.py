import csv
import os
import sys
import torch
from torch.utils.data import DataLoader

from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SPLITS = ["train", "val", "test_id", "test_ood_256", "test_ood_512",
          "stress_gap_512", "stress_overwrite_512"]


def load_model(checkpoint_path):
    model = StateTracker().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def evaluate_split(model, split_name):
    ds = StateTrackingDataset(f"sample_data/dataset/{split_name}.jsonl.gz")
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_batch)
    overall_correct, overall_total = 0, 0
    by_gap = {}
    by_overwrite = {}
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        logits = model(input_ids)
        preds = logits.argmax(dim=-1)
        mask = targets != -100
        overall_correct += (preds[mask] == targets[mask]).sum().item()
        overall_total += mask.sum().item()
        for i in range(input_ids.size(0)):
            probe_idx = batch["probe_index"][i]
            if probe_idx is None:
                continue
            correct_i = int(preds[i, probe_idx].item() == targets[i, probe_idx].item())
            gap = batch["probe_gap"][i]
            if gap is not None:
                by_gap.setdefault(gap, [0, 0]); by_gap[gap][0] += correct_i; by_gap[gap][1] += 1
            ow = batch["overwrite_count"][i]
            if ow is not None:
                by_overwrite.setdefault(ow, [0, 0]); by_overwrite[ow][0] += correct_i; by_overwrite[ow][1] += 1
    overall_acc = overall_correct / overall_total if overall_total else float("nan")
    return overall_acc, overall_total, by_gap, by_overwrite


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"
    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    output_path = f"results/metrics_{stem}.csv"

    model = load_model(checkpoint_path)
    rows = []
    for split in SPLITS:
        acc, total, by_gap, by_overwrite = evaluate_split(model, split)
        rows.append({"split": split, "metric": "overall_accuracy", "bucket": "", "value": acc, "n": total})
        for gap, (c, t) in sorted(by_gap.items()):
            rows.append({"split": split, "metric": "accuracy_by_probe_gap", "bucket": gap, "value": c/t, "n": t})
        for ow, (c, t) in sorted(by_overwrite.items()):
            rows.append({"split": split, "metric": "accuracy_by_overwrite_count", "bucket": ow, "value": c/t, "n": t})
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "metric", "bucket", "value", "n"])
        writer.writeheader(); writer.writerows(rows)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()