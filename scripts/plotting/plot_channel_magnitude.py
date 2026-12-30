# plot_channel_magnitude.py
import os
import random
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from generate_dataset import KEYS, NUM_VALUES
from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

DATA_PATH = "sample_data/dataset/train.jsonl.gz"
CKPT = "checkpoints/baseline.pt"


def extract_channel_magnitude(model, input_ids):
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
        u = F.silu(x_conv)
        x_dbl = mixer.x_proj(u)
        delta_raw, B, C = x_dbl.split([args.dt_rank, args.d_state, args.d_state], dim=-1)
        delta = F.softplus(mixer.dt_proj(delta_raw))
        return (delta * u).abs()  # (b, l, d_inner)


def collect_occurrences(ckpt_path):
    model = StateTracker()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    ds = StateTrackingDataset(DATA_PATH)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)

    occurrences = {k: [] for k in KEYS}
    for batch in loader:
        input_ids = batch["input_ids"]
        lengths = batch["lengths"]
        mag = extract_channel_magnitude(model, input_ids)
        for i in range(input_ids.size(0)):
            length = lengths[i].item()
            for t in range(length):
                tok = input_ids[i, t].item()
                if 1 <= tok <= 32:
                    key = KEYS[(tok - 1) // NUM_VALUES]
                    occurrences[key].append(mag[i, t].clone())
    return occurrences


def mean_vec(vecs):
    return torch.stack(vecs, dim=0).mean(dim=0)


def cosine(v1, v2):
    return F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()


def main():
    os.makedirs("plots", exist_ok=True)
    occurrences = collect_occurrences(CKPT)

    means = {k: mean_vec(occurrences[k]) for k in KEYS}
    mat = np.zeros((len(KEYS), len(KEYS)))
    for i, k1 in enumerate(KEYS):
        for j, k2 in enumerate(KEYS):
            mat[i, j] = cosine(means[k1], means[k2])

    random.seed(0)
    split_half_sims = []
    for k in KEYS:
        vecs = occurrences[k]
        idx = list(range(len(vecs))); random.shuffle(idx)
        half = len(idx) // 2
        v1 = mean_vec([vecs[i] for i in idx[:half]])
        v2 = mean_vec([vecs[i] for i in idx[half:]])
        split_half_sims.append(cosine(v1, v2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    im = axes[0].imshow(mat, vmin=0, vmax=1, cmap="viridis")
    axes[0].set_xticks(range(len(KEYS))); axes[0].set_xticklabels(list(KEYS))
    axes[0].set_yticks(range(len(KEYS))); axes[0].set_yticklabels(list(KEYS))
    axes[0].set_title("Channel-magnitude similarity across keys")
    for i in range(len(KEYS)):
        for j in range(len(KEYS)):
            axes[0].text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                         color="white" if mat[i, j] < 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=axes[0], label="cosine similarity")

    axes[1].bar(list(KEYS), split_half_sims, color="gray")
    axes[1].axhline(1.0, color="red", linestyle="--", linewidth=1)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Within-key split-half noise floor")
    axes[1].set_ylabel("cosine similarity")

    plt.tight_layout()
    plt.savefig("plots/channel_magnitude_and_noise_floor.png", dpi=200)
    print("saved plots/channel_magnitude_and_noise_floor.png")


if __name__ == "__main__":
    main()