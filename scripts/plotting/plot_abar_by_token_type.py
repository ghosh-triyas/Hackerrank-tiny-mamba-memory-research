# plot_abar_by_token_type.py
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from generate_dataset import KEYS
from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

CHECKPOINTS = {
    "Baseline": "checkpoints/baseline.pt",
    "Adaptive Retention (lambda=0.05)": "checkpoints/adaptive_retention.pt",
    "Length-augmented (longctx)": "checkpoints/longctx.pt",
}
DATA_PATH = "sample_data/dataset/stress_gap_512.jsonl.gz"
QUERY_BASE = 33


def extract_abar(model, input_ids):
    mixer = model.backbone.layers[0].mixer
    norm = model.backbone.layers[0].norm
    embedding = model.backbone.embedding
    args = mixer.args
    with torch.no_grad():
        x = embedding(input_ids)
        x = norm(x)
        x_and_res = mixer.in_proj(x)
        x_in, _res = x_and_res.chunk(2, dim=-1)
        x_in_t = x_in.transpose(1, 2)
        x_conv = mixer.conv1d(x_in_t)[..., :x_in_t.shape[-1]]
        x_conv = x_conv.transpose(1, 2)
        x_act = F.silu(x_conv)
        x_dbl = mixer.x_proj(x_act)
        delta_raw, B, C = x_dbl.split([args.dt_rank, args.d_state, args.d_state], dim=-1)
        delta = F.softplus(mixer.dt_proj(delta_raw))
        A = -torch.exp(mixer.A_log.float())
        abar = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        return abar.mean(dim=(-1, -2))  # (b, l)


def bucket_by_token_type(ckpt_path):
    model = StateTracker()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    ds = StateTrackingDataset(DATA_PATH)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)

    buckets = {"NOOP": [], "SET_other": [], "QUERY_other": [], "focus_SET": [], "focus_QUERY": []}
    for batch in loader:
        input_ids = batch["input_ids"]
        lengths = batch["lengths"]
        abar = extract_abar(model, input_ids)
        for i in range(input_ids.size(0)):
            length = lengths[i].item()
            probe_idx = batch["probe_index"][i]
            for t in range(length):
                tok = input_ids[i, t].item()
                val = abar[i, t].item()
                if tok == 0:
                    buckets["NOOP"].append(val)
                elif 1 <= tok <= 32:
                    buckets["focus_SET" if t == 0 else "SET_other"].append(val)
                elif QUERY_BASE <= tok < QUERY_BASE + len(KEYS):
                    buckets["focus_QUERY" if t == probe_idx else "QUERY_other"].append(val)

    return {k: float(np.mean(v)) if v else 0.0 for k, v in buckets.items()}


def main():
    os.makedirs("plots", exist_ok=True)
    labels = ["NOOP", "SET_other", "QUERY_other", "focus_SET", "focus_QUERY"]
    results = {name: bucket_by_token_type(ckpt) for name, ckpt in CHECKPOINTS.items()}

    x = np.arange(len(labels))
    width = 0.25
    plt.figure(figsize=(9, 5))
    for i, (name, vals) in enumerate(results.items()):
        plt.bar(x + i * width, [vals[l] for l in labels], width, label=name)

    plt.xticks(x + width, labels)
    plt.ylabel("mean A-bar (typical per-step retention)")
    plt.title("Mean retention factor by token type")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/abar_by_token_type.png", dpi=200)
    print("saved plots/abar_by_token_type.png")


if __name__ == "__main__":
    main()