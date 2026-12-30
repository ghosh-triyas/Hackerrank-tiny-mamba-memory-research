from data.dataset import StateTrackingDataset, collate_batch
from torch.utils.data import DataLoader

ds = StateTrackingDataset("sample_data/dataset/val.jsonl.gz")
print("num examples:", len(ds))

loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_batch)
batch = next(iter(loader))

print("input_ids shape:", batch["input_ids"].shape)
print("targets shape:", batch["targets"].shape)
print("first row input_ids[:20]:", batch["input_ids"][0][:20].tolist())
print("first row targets[:20]:", batch["targets"][0][:20].tolist())
print("probe_gap:", batch["probe_gap"])