import gzip
import json
import torch
from torch.utils.data import Dataset

from generate_dataset import encode_event


class StateTrackingDataset(Dataset):
    """Loads one split (.jsonl.gz file) of the SET/QUERY/NOOP dataset into memory,
    encoding events as token IDs and converting null labels to -100 for cross_entropy."""

    def __init__(self, jsonl_gz_path):
        self.examples = []
        with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                input_ids = [encode_event(e) for e in row["events"]]
                targets = [(-100 if t is None else t) for t in row["query_targets"]]
                self.examples.append({
                    "sample_id": row["sample_id"],
                    "input_ids": input_ids,
                    "targets": targets,
                    "probe_index": row["probe_index"],
                    "probe_gap": row["probe_gap"],
                    "overwrite_count": row["overwrite_count"],
                })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return {
            "sample_id": ex["sample_id"],
            "input_ids": torch.tensor(ex["input_ids"], dtype=torch.long),
            "targets": torch.tensor(ex["targets"], dtype=torch.long),
            "probe_index": ex["probe_index"],
            "probe_gap": ex["probe_gap"],
            "overwrite_count": ex["overwrite_count"],
        }

def collate_batch(batch, pad_token_id=0, pad_label=-100):
    max_len = max(item["input_ids"].size(0) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    targets = torch.full((len(batch), max_len), pad_label, dtype=torch.long)
    lengths = []
    for i, item in enumerate(batch):
        length = item["input_ids"].size(0)
        input_ids[i, :length] = item["input_ids"]
        targets[i, :length] = item["targets"]
        lengths.append(length)
    return {
        "input_ids": input_ids, "targets": targets,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "sample_id": [item["sample_id"] for item in batch],
        "probe_index": [item["probe_index"] for item in batch],
        "probe_gap": [item["probe_gap"] for item in batch],
        "overwrite_count": [item["overwrite_count"] for item in batch],
    }   