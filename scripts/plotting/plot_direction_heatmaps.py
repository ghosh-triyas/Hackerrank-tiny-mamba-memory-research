# plot_direction_heatmaps.py
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from generate_dataset import KEYS, NUM_VALUES
from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

DATA_PATH = "sample_data/dataset/train.jsonl.gz"
QUERY_BASE = 33


def extract_B_C(model, input_ids):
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
    return B, C


def mean_vector_per_key(ckpt_path, which="B", query_side=False):
    model = StateTracker()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    ds = StateTrackingDataset(DATA_PATH)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    d_state = model.backbone.layers[0].mixer.args.d_state

    vec_sum = {k: torch.zeros(d_state) for k in KEYS}
    vec_count = {k: 0 for k in KEYS}

    for batch in loader:
        input_ids = batch["input_ids"]
        lengths = batch["lengths"]
        B, C = extract_B_C(model, input_ids)
        target = C if which == "C" else B
        for i in range(input_ids.size(0)):
            length = lengths[i].item()
            for t in range(length):
                tok = input_ids[i, t].item()
                if not query_side and 1 <= tok <= 32:
                    key = KEYS[(tok - 1) // NUM_VALUES]
                    vec_sum[key] += target[i, t]; vec_count[key] += 1
                elif query_side and QUERY_BASE <= tok < QUERY_BASE + len(KEYS):
                    key = KEYS[tok - QUERY_BASE]
                    vec_sum[key] += target[i, t]; vec_count[key] += 1

    return {k: (vec_sum[k] / max(vec_count[k], 1)) for k in KEYS}


def cosine_matrix(mean_vecs):
    mat = np.zeros((len(KEYS), len(KEYS)))
    for i, k1 in enumerate(KEYS):
        for j, k2 in enumerate(KEYS):
            mat[i, j] = F.cosine_similarity(mean_vecs[k1].unsqueeze(0), mean_vecs[k2].unsqueeze(0)).item()
    return mat


def plot_heatmap(mat, title, path):
    plt.figure(figsize=(5.5, 5))
    im = plt.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r")
    plt.xticks(range(len(KEYS)), list(KEYS)); plt.yticks(range(len(KEYS)), list(KEYS))
    plt.colorbar(im, label="cosine similarity")
    plt.title(title)
    for i in range(len(KEYS)):
        for j in range(len(KEYS)):
            plt.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                     color="white" if abs(mat[i, j]) > 0.5 else "black", fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    print(f"saved {path}")


def main():
    os.makedirs("plots", exist_ok=True)
    plot_heatmap(cosine_matrix(mean_vector_per_key("checkpoints/baseline.pt", "B", False)),
                 "B-direction similarity at SET(key), baseline", "plots/b_direction_baseline.png")
    plot_heatmap(cosine_matrix(mean_vector_per_key("checkpoints/baseline.pt", "C", True)),
                 "C-direction similarity at QUERY(key), baseline", "plots/c_direction_baseline.png")
    plot_heatmap(cosine_matrix(mean_vector_per_key("checkpoints/longctx.pt", "C", True)),
                 "C-direction similarity at QUERY(key), length-augmented", "plots/c_direction_longctx.png")


if __name__ == "__main__":
    main()