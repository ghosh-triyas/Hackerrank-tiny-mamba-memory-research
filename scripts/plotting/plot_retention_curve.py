# plot_retention_curve.py
import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

CHECKPOINTS = {
    "Baseline": "checkpoints/baseline.pt",
    "Adaptive Retention (lambda=0.05)": "checkpoints/adaptive_retention.pt",
    "Adaptive Retention (lambda=0.5)": "checkpoints/adaptive_retention_lam0p5.pt",
}
DATA_PATH = "sample_data/dataset/stress_gap_512.jsonl.gz"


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
        abar_scalar = abar.mean(dim=(-1, -2))  # (b, l) "typical" per-step retention
    return abar_scalar


def retention_curve(ckpt_path, max_examples=200):
    model = StateTracker()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    ds = StateTrackingDataset(DATA_PATH)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)

    all_cumprod, seen = [], 0
    for batch in loader:
        input_ids = batch["input_ids"]
        lengths = batch["lengths"]
        abar = extract_abar(model, input_ids)
        for i in range(input_ids.size(0)):
            length = lengths[i].item()
            if length < 512:
                continue
            cumprod = torch.cumprod(abar[i, :length], dim=0)
            all_cumprod.append(cumprod[:512])
            seen += 1
            if seen >= max_examples:
                break
        if seen >= max_examples:
            break

    return torch.stack(all_cumprod, dim=0).mean(dim=0).numpy()


def main():
    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(7, 5))
    for label, ckpt in CHECKPOINTS.items():
        curve = retention_curve(ckpt)
        plt.plot(range(len(curve)), curve, label=label)

    plt.yscale("log")
    plt.xlabel("timestep t (signal written at t=0)")
    plt.ylabel("retained fraction (log scale)")
    plt.title("Cumulative retained signal vs. gap length")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/retention_curve.png", dpi=200)
    print("saved plots/retention_curve.png")


if __name__ == "__main__":
    main()